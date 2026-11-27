# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
"""Conditional VAE for ACT action chunks."""
import torch
from torch import nn
from .backbone import build_backbone, build_tactile_backbone
from .transformer import build_transformer, TransformerEncoder, TransformerEncoderLayer

import numpy as np



def reparametrize(mu, logvar):
    std = logvar.div(2).exp()
    eps = std.new_empty(std.shape).normal_()
    return mu + std * eps


def get_sinusoid_encoding_table(n_position, d_hid):

    def get_position_angle_vec(position):
        return [position / np.power(10000, 2 * (hid_j // 2) / d_hid) for hid_j in range(d_hid)]

    sinusoid_table = np.array([get_position_angle_vec(pos_i) for pos_i in range(n_position)])
    sinusoid_table[:, 0::2] = np.sin(sinusoid_table[:, 0::2])  # dim 2i
    sinusoid_table[:, 1::2] = np.cos(sinusoid_table[:, 1::2])  # dim 2i+1

    return torch.FloatTensor(sinusoid_table).unsqueeze(0)


class DETRVAE(nn.Module):
    """Predict a chunk of robot actions from the current observations and a latent sample."""

    def __init__(self, backbones, transformer, encoder, state_dim, num_queries, camera_names, tactile_names):
        super().__init__()
        self.camera_names = camera_names
        self.tactile_names = tactile_names
        self.vectorize_backbones = False
        self.transformer = transformer
        self.encoder = encoder
        hidden_dim = transformer.d_model
        self.action_head = nn.Linear(hidden_dim, state_dim)
        self.is_pad_head = nn.Linear(hidden_dim, 1)
        self.query_embed = nn.Embedding(num_queries, hidden_dim)
        self.vision_input_proj = nn.Conv2d(backbones[0].num_channels, hidden_dim, kernel_size=1)
        if tactile_names:
            self.tactile_input_proj = nn.Conv2d(backbones[1].num_channels, hidden_dim, kernel_size=1)
        self.backbones = nn.ModuleList(backbones)
        self.input_proj_robot_state = nn.Linear(state_dim, hidden_dim)

        # encoder extra parameters
        self.latent_dim = 32  # final size of latent z # TODO tune
        self.cls_embed = nn.Embedding(1, hidden_dim)  # extra cls token embedding
        self.encoder_action_proj = nn.Linear(state_dim, hidden_dim)  # project action to embedding
        self.encoder_joint_proj = nn.Linear(state_dim, hidden_dim)  # project qpos to embedding
        self.latent_proj = nn.Linear(hidden_dim, self.latent_dim * 2)  # project hidden state to latent std, var
        self.register_buffer('pos_table', get_sinusoid_encoding_table(1 + 1 + num_queries,
                                                                      hidden_dim))  # [CLS], qpos, a_seq

        # decoder extra parameters
        self.latent_out_proj = nn.Linear(self.latent_dim, hidden_dim)  # project latent sample to embedding
        self.additional_pos_embed = nn.Embedding(2, hidden_dim)  # learned position embedding for proprio and latent

    def _view_features(self, images, backbone, projection):
        batch, views = images.shape[:2]
        if self.vectorize_backbones:
            # Both shared backbones use frozen batch normalization. Each view keeps its own tokens.
            flat = images.flatten(0, 1).contiguous(memory_format=torch.channels_last)
            features, position = backbone(flat)
            tokens = projection(features[0]).flatten(2).unflatten(0, (batch, views))
            return tokens.transpose(1, 2).flatten(2), position[0][:1].flatten(2).repeat(1, 1, views)
        features, positions = [], []
        for view in images.unbind(1):
            values, grid = backbone(view)
            features.append(projection(values[0]).flatten(2))
            positions.append(grid[0].flatten(2))
        return torch.cat(features, dim=2), torch.cat(positions, dim=2)

    def forward(self, qpos, cam_image, tac_image=None, *, actions=None, is_pad=None):
        """Encode the current views and joints, using action labels for the training latent."""
        bs = qpos.shape[0]
        if actions is not None:
            cls = self.cls_embed.weight.unsqueeze(0).repeat(bs, 1, 1)
            joints = self.encoder_joint_proj(qpos).unsqueeze(1)
            tokens = torch.cat((cls, joints, self.encoder_action_proj(actions)), dim=1).transpose(0, 1)
            # CLS and the current joint state are present even when the action chunk is padded.
            prefix_mask = torch.zeros((bs, 2), dtype=torch.bool, device=qpos.device)
            mask = torch.cat((prefix_mask, is_pad), dim=1)
            pos = self.pos_table.transpose(0, 1)
            encoded = self.encoder(tokens, pos=pos, src_key_padding_mask=mask)
            mu, logvar = self.latent_proj(encoded[0]).chunk(2, dim=-1)
            latent_sample = reparametrize(mu, logvar)
        else:
            mu = logvar = None
            latent_sample = torch.zeros((bs, self.latent_dim), dtype=torch.float32, device=qpos.device)
        latent_input = self.latent_out_proj(latent_sample)

        src, pos = self._view_features(cam_image[:, :len(self.camera_names)], self.backbones[0],
                                       self.vision_input_proj)
        if self.tactile_names:
            tactile, tactile_pos = self._view_features(tac_image[:, :len(self.tactile_names)], self.backbones[1],
                                                       self.tactile_input_proj)
            src = torch.cat((src, tactile), dim=2)
            pos = torch.cat((pos, tactile_pos), dim=2)
        proprio_input = self.input_proj_robot_state(qpos)
        hs = self.transformer(src, self.query_embed.weight, pos, latent_input, proprio_input,
                              self.additional_pos_embed.weight)[0]
        a_hat = self.action_head(hs)
        is_pad_hat = self.is_pad_head(hs)
        return a_hat, is_pad_hat, [mu, logvar]


def build_encoder(args):
    layer = TransformerEncoderLayer(args.hidden_dim, args.nheads, args.dim_feedforward, args.dropout,
                                    "relu", args.pre_norm)
    norm = nn.LayerNorm(args.hidden_dim) if args.pre_norm else None
    return TransformerEncoder(layer, args.enc_layers, norm)


def build(args, *, pretrained_vision=True):
    backbones = [build_backbone(args, pretrained=pretrained_vision)]
    if args.tactile_names:
        backbones.append(build_tactile_backbone(args))
    model = DETRVAE(
        backbones,
        build_transformer(args),
        build_encoder(args),
        state_dim=args.state_dim,
        num_queries=args.chunk_size,
        camera_names=args.camera_names,
        tactile_names=args.tactile_names,
    )

    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("number of parameters: %.2fM" % (n_parameters / 1e6, ))

    return model

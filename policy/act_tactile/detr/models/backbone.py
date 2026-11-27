# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
"""
Backbone modules.
"""
import torch
import torchvision
from torch import nn
from torchvision.models._utils import IntermediateLayerGetter
from typing import Literal

from ..util.misc import is_main_process

from .position_encoding import build_position_encoding



class FrozenBatchNorm2d(torch.nn.Module):
    """
    BatchNorm2d where the batch statistics and the affine parameters are fixed.

    Copy-paste from torchvision.misc.ops with added eps before rqsrt,
    without which any other policy_models than torchvision.policy_models.resnet[18,34,50,101]
    produce nans.
    """

    def __init__(self, n):
        super(FrozenBatchNorm2d, self).__init__()
        self.register_buffer("weight", torch.ones(n))
        self.register_buffer("bias", torch.zeros(n))
        self.register_buffer("running_mean", torch.zeros(n))
        self.register_buffer("running_var", torch.ones(n))

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys,
                              error_msgs):
        num_batches_tracked_key = prefix + 'num_batches_tracked'
        if num_batches_tracked_key in state_dict:
            del state_dict[num_batches_tracked_key]

        super(FrozenBatchNorm2d, self)._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys,
                                                             unexpected_keys, error_msgs)

    def forward(self, x):
        if x.dtype in (torch.bfloat16, torch.float16):
            return torch.nn.functional.batch_norm(x, self.running_mean, self.running_var,
                                                  self.weight, self.bias, training=False, eps=1e-5)
        # move reshapes to the beginning
        # to make it fuser-friendly
        w = self.weight.reshape(1, -1, 1, 1)
        b = self.bias.reshape(1, -1, 1, 1)
        rv = self.running_var.reshape(1, -1, 1, 1)
        rm = self.running_mean.reshape(1, -1, 1, 1)
        eps = 1e-5
        scale = w * (rv + eps).rsqrt()
        bias = b - rm * scale
        return x * scale + bias


def _feature_maps(backbone, intermediate):
    layers = {"layer1": "0", "layer2": "1", "layer3": "2", "layer4": "3"} if intermediate else {"layer4": "0"}
    return IntermediateLayerGetter(backbone, return_layers=layers)


def _with_positions(maps, position_embedding):
    features = list(maps.values())
    return features, [position_embedding(x).to(x.dtype) for x in features]


class BackboneBase(nn.Module):

    def __init__(self, backbone: nn.Module, num_channels: int, return_interm_layers: bool):
        super().__init__()
        self.body = _feature_maps(backbone, return_interm_layers)
        self.num_channels = num_channels

    def forward(self, tensor):
        return self.body(tensor)


class Backbone(BackboneBase):
    """ResNet backbone with frozen BatchNorm."""

    def __init__(self, name: str, return_interm_layers: bool, dilation: bool, *, pretrained=True):
        weights = None
        if pretrained and is_main_process():
            weights = torchvision.models.get_model_weights(name).IMAGENET1K_V1
        backbone = getattr(torchvision.models, name)(replace_stride_with_dilation=[False, False, dilation],
                                                    weights=weights, norm_layer=FrozenBatchNorm2d)
        num_channels = 512 if name in ('resnet18', 'resnet34') else 2048
        super().__init__(backbone, num_channels, return_interm_layers)


class Joiner(nn.Sequential):
    def __init__(self, backbone, position_embedding):
        super().__init__(backbone, position_embedding)

    def forward(self, images):
        return _with_positions(self[0](images), self[1])


def build_backbone(args, *, pretrained=True):
    position_embedding = build_position_encoding(args)
    backbone = Backbone(args.backbone, args.masks, args.dilation, pretrained=pretrained)
    model = Joiner(backbone, position_embedding)
    model.num_channels = backbone.num_channels
    return model

class TactileBackbone(nn.Module):
    """ResNet backbone with frozen BatchNorm."""

    def __init__(self, name: str, ckpt: str | None, return_interm_layers: bool,
                 position_embedding, tactile_type: Literal['feat', 'full'], *, hidden_dim: int = 512):
        super().__init__()

        self.num_channels = 512 if name in ('resnet18', 'resnet34') else 2048
        backbone = torchvision.models.resnet18(num_classes=self.num_channels, norm_layer=FrozenBatchNorm2d)
        if ckpt:
            weights = torch.load(ckpt, map_location="cpu", weights_only=True)
            backbone.load_state_dict({key.removeprefix("backbone."): value for key, value in weights.items()
                                      if key.startswith("backbone.")})

        self.tactile_type = tactile_type
        if self.tactile_type == 'feat':
            self.backbone = backbone
            self.position_embedding = nn.Embedding(1, hidden_dim)
        else:
            self.backbone = _feature_maps(backbone, return_interm_layers)
            self.position_embedding = position_embedding
 
    def forward(self, x):
        features = self.backbone(x)
        if self.tactile_type == 'full':
            return _with_positions(features, self.position_embedding)
        return [features[:, :, None, None]], [self.position_embedding.weight[:, :, None, None]]

def build_tactile_backbone(args):
    position_embedding = build_position_encoding(args)
    return TactileBackbone(args.tactile_backbone, args.tactile_ckpt,
                          args.tactile_masks, position_embedding, args.tactile_type, hidden_dim=args.hidden_dim)

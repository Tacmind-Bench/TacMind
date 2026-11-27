"""Build the local DETR model for ACT Tactile."""

from argparse import Namespace


def build_model(*, device, chunk_size, model_options, initialize_backbones=True):
    import torch

    from .models.detr_vae import build

    options = dict(state_dim=8, chunk_size=chunk_size, hidden_dim=512, dim_feedforward=3200,
                   position_embedding="sine", lr_vision_backbone=1e-5, lr_tactile_backbone=1e-5,
                   masks=False, dilation=False, backbone="resnet18", nheads=8, enc_layers=4,
                   dec_layers=7, pre_norm=False, dropout=.1, camera_names=(), tactile_names=(),
                   tactile_type="feat", tactile_masks=False, tactile_backbone="resnet18", tactile_ckpt=None)
    options.update(model_options)
    if not initialize_backbones:
        options["tactile_ckpt"] = None
    model = build(Namespace(**options), pretrained_vision=initialize_backbones)
    model.vectorize_backbones = options.get("vectorize_backbones", False)
    if options.get("fast_attention", False):
        for layer in (*model.encoder.layers, *model.transformer.encoder.layers, *model.transformer.decoder.layers):
            layer.need_weights = False
    # All nine measured joints are available even when the action has eight dimensions.
    hidden = options["hidden_dim"]
    condition_size = 9 + options.get("task_count", 0)
    model.input_proj_robot_state = torch.nn.Linear(condition_size, hidden)
    model.encoder_joint_proj = torch.nn.Linear(condition_size, hidden)
    return model.to(device)

"""Inference for two-view, joint-relative ACT co-training checkpoints."""
import torch
from safetensors import safe_open
from safetensors.torch import load_model
from torchvision.transforms.functional import resize

from policy.processed import TemporalEnsembler

from .detr import build_model


class RelativeACT:
    needs_observation = True

    def __init__(self, checkpoint, config, binding, task_index, *, device, horizon):
        self.device = device
        self.views = config["image_inputs"]
        coefficient = config["temporal_ensemble_coeff"]
        task_count = config["task_condition_dim"]
        self.condition = torch.eye(task_count, device=device)[task_index]
        options = dict(camera_names=self.views, task_count=task_count,
                       enc_layers=config["encoder_layers"], dec_layers=config["decoder_layers"])
        self.model = build_model(device=device, chunk_size=config["chunk_size"], model_options=options,
                                 initialize_backbones=False).eval()
        load_model(self.model, checkpoint / "model.safetensors", strict=True)
        if task_index in binding.get("task_arm_heads", ()):
            head = self.model.action_head
            with safe_open(checkpoint / "task_arm_heads.safetensors", framework="pt") as tensors, torch.no_grad():
                for name, parameter in (("weight", head.weight), ("bias", head.bias)):
                    arm = tensors.get_tensor(f"{task_index}.{name}")
                    if arm.shape != parameter[:-1].shape or not torch.isfinite(arm).all():
                        raise ValueError(f"Invalid ACT arm head {name} for task {task_index}")
                    parameter[:-1].copy_(arm)
        self.stats = {key: {name: torch.tensor(values, dtype=torch.float32, device=device)
                            for name, values in row.items() if name in ("mean", "std")}
                      for key, row in binding["stats"].items()}
        self.ensemble = TemporalEnsembler(coefficient, horizon, float64=True)

    def reset(self):
        self.ensemble.reset()

    def _normalize(self, key, value):
        stats = self.stats[key]
        return (value - stats["mean"]) / stats["std"]

    @torch.inference_mode()
    def select_action(self, observation):
        state = observation["observation.state"].to(self.device)
        condition = torch.cat((self._normalize("observation.state", state), self.condition))[None]
        images = []
        for camera in self.views:
            key = f"observation.images.{camera}"
            pixels = observation[key].to(self.device)
            if pixels.dtype == torch.uint8:
                pixels = pixels.float().div_(255)
            pixels = resize(pixels[None], [256, 256], antialias=True)
            images.append(self._normalize(key, pixels))
        prediction, _, _ = self.model(condition, torch.stack(images, dim=1))
        stats = self.stats["action"]
        targets = (prediction[:, :self.ensemble.chunk_size] * stats["std"] + stats["mean"]).double()
        targets[..., :7] += state[:7].double()
        return self.ensemble.update(targets).float()

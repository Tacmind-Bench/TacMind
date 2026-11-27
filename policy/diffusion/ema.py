"""EMA for the LeRobot training loop, with separate inference and resume weights."""
from contextlib import contextmanager
import json
from pathlib import Path

import torch

from policy.adapters import temporary_attribute


class EMA:
    def __init__(self, model, config):
        self.config = config
        self.steps = 0
        self.shadow = {name: p.detach().clone() for name, p in model.named_parameters()}
        self._signature = None
        self._groups = {}

    @torch.no_grad()
    def update(self, model):
        self.steps += 1
        decay = min(self.config.decay, 1 - (1 + (self.steps - 1) / self.config.inv_gamma) ** -self.config.power)
        signature = tuple((name, id(p), p.device, p.dtype, p.requires_grad) for name, p in model.named_parameters())
        if signature != self._signature:
            groups = {}
            for name, parameter in model.named_parameters():
                self.shadow[name] = self.shadow[name].to(parameter)
                key = (parameter.device, parameter.dtype, parameter.requires_grad)
                values, parameters = groups.setdefault(key, ([], []))
                values.append(self.shadow[name])
                parameters.append(parameter)
            self._groups, self._signature = groups, signature
        for (_, _, trainable), (values, parameters) in self._groups.items():
            if trainable:
                torch._foreach_lerp_(values, parameters, 1 - decay)
            else:
                torch._foreach_copy_(values, parameters)

    @contextmanager
    @torch.no_grad()
    def applied(self, model):
        online = {name: p.detach().clone() for name, p in model.named_parameters()}
        try:
            for name, parameter in model.named_parameters():
                parameter.copy_(self.shadow[name])
            yield
        finally:
            for name, parameter in model.named_parameters():
                parameter.copy_(online[name])

    def save(self, checkpoint, model):
        from safetensors.torch import save_model

        folder = Path(checkpoint) / "training_state"
        folder.mkdir(parents=True, exist_ok=True)
        save_model(model, folder / "online_model.safetensors")
        (folder / "ema.json").write_text(json.dumps(dict(steps=self.steps)))

    def resume(self, checkpoint, model):
        from safetensors.torch import load_model

        folder = Path(checkpoint) / "training_state"
        metadata = json.loads((folder / "ema.json").read_text())
        self.steps = metadata["steps"]
        # make_policy loaded the inference (EMA) weights; keep those in shadow,
        # then restore the online weights that correspond to the saved optimizer.
        load_model(model, folder / "online_model.safetensors", strict=True)


@contextmanager
def training_ema(trainer, cfg, model):
    """Track the loaded diffusion policy through optimizer updates and saves."""
    ema = EMA(model, cfg.ema)
    if cfg.resume:
        ema.resume(cfg.checkpoint_path, model)
    original_update, original_save = trainer.update_policy, trainer.save_checkpoint

    def update(train_metrics, policy, batch, optimizer, grad_clip_norm, accelerator, **kwargs):
        result = original_update(train_metrics, policy, batch, optimizer, grad_clip_norm,
                                 accelerator=accelerator, **kwargs)
        if not accelerator.optimizer_step_was_skipped:
            ema.update(accelerator.unwrap_model(policy))
        return result

    def save(*, policy, checkpoint_dir, **kwargs):
        ema.save(checkpoint_dir, policy)
        with ema.applied(policy):
            return original_save(policy=policy, checkpoint_dir=checkpoint_dir, **kwargs)

    with (temporary_attribute(trainer, "update_policy", update),
          temporary_attribute(trainer, "save_checkpoint", save)):
        yield

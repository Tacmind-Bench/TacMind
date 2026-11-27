"""Train UniVTAC's native DETRVAE with separate state and action projections."""
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from benchmark.io import write_json
from policy.act_tactile.data import data_loader
from policy.act_tactile.detr import build_model as build_detr
from policy.config import cameras
from policy.data import EpisodeDataset
from policy.checkpoint import atomic_checkpoint, bind_checkpoint, update_last


def build_model(cfg, *, initialize_backbones=True):
    options = {"camera_names": ["agentview", "wristview"], "tactile_names": ["gsmini_left", "gsmini_right"],
               **cfg["model"]}
    return build_detr(device=cfg["device"], chunk_size=cfg["chunk_size"], model_options=options,
                      initialize_backbones=initialize_backbones)


def statistics(dataset, *, relative_joint=False):
    result = {}
    for key in ("state", "action"):
        values = np.concatenate([arrays[key] for arrays in dataset.arrays.values()])
        result[key + "_mean"] = values.mean(axis=0)
        result[key + "_std"] = np.maximum(values.std(axis=0), .01)
    if relative_joint:
        # Every future target in a chunk uses the observation at its origin.
        # Fit these actual valid labels, excluding padding and retaining the
        # original absolute-gripper statistics.
        total, square, count = np.zeros(7), np.zeros(7), 0
        for arrays in dataset.arrays.values():
            targets, states = arrays["action"], arrays["state"]
            for offset in range(min(dataset.horizon, len(targets))):
                delta = targets[offset:, :7].astype(np.float64) - states[:len(targets) - offset, :7]
                total += delta.sum(axis=0)
                square += np.square(delta).sum(axis=0)
                count += len(delta)
        mean = total / count
        result["action_mean"][:7] = mean
        result["action_std"][:7] = np.maximum(np.sqrt(np.maximum(square / count - mean**2, 0)), .01)
    return result


def image_batch(images, *, byte_resize=False):
    from torchvision.transforms import functional as F

    if byte_resize:
        # Packed checkpoints were trained on byte-domain resizing.
        batch = [F.resize(torch.from_numpy(image).permute(2, 0, 1), [256, 256], antialias=True)
                 for image in images]
        return torch.stack(batch).float().div_(255)
    if all(image.shape == images[0].shape for image in images):
        # Stack bytes before conversion, avoiding a second full float-image copy.
        batch = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).contiguous()
        batch = batch.to(dtype=torch.get_default_dtype()).div_(255)
        return F.resize(batch, [256, 256], antialias=True)
    return torch.stack([F.resize(F.to_tensor(image), [256, 256], antialias=True) for image in images])


def _observation(sample, stats):
    state = torch.from_numpy((sample["state"] - stats["state_mean"]) / stats["state_std"]).float()
    images = [sample[view] for view in cameras("act_tactile")]
    return state, images[:2], images[2:]


def inputs(sample, stats, *, byte_resize=False):
    state, vision, tactile = _observation(sample, stats)
    return (state, _normalize_vision(image_batch(vision, byte_resize=byte_resize)),
            image_batch(tactile, byte_resize=byte_resize))


class TrainingDataset:
    def __init__(self, dataset, stats, *, relative_joint=False):
        self.dataset, self.stats = dataset, stats
        self.relative_joint = relative_joint

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        sample = self.dataset[index]
        if self.relative_joint:
            sample["actions"][:, :7] -= sample["state"][:7]
        # Upstream's indexed dataset pads with zero targets before normalization.
        sample["actions"][sample["is_pad"]] = 0
        action = (sample["actions"] - self.stats["action_mean"]) / self.stats["action_std"]
        state, vision, tactile = _observation(sample, self.stats)
        return (state, torch.from_numpy(np.stack(vision)), torch.from_numpy(np.stack(tactile)),
                torch.from_numpy(action).float(), torch.from_numpy(sample["is_pad"]))


def single_task_dataset(cfg):
    dataset = EpisodeDataset(cfg["prepared_root"], cfg["chunk_size"], cameras("act_tactile"))
    relative = cfg.get("action_space") == "relative_joint"
    stats = statistics(dataset, relative_joint=relative)
    return TrainingDataset(dataset, stats, relative_joint=relative)


@lru_cache(maxsize=16)
def _vision_statistics(device, dtype):
    mean = torch.tensor([.485, .456, .406], device=device, dtype=dtype).view(3, 1, 1)
    std = torch.tensor([.229, .224, .225], device=device, dtype=dtype).view(3, 1, 1)
    return mean, std


def _normalize_vision(images):
    mean, std = _vision_statistics(images.device, images.dtype)
    return images.sub_(mean).div_(std)


def prepare_batch(batch, device):
    state, vision, tactile, actions, padding = [value.to(device, non_blocking=True) for value in batch]
    from torchvision.transforms import functional as F
    def resize(images):
        batch, views, height, width, _ = images.shape
        images = images.reshape(batch * views, height, width, 3).permute(0, 3, 1, 2).float().div_(255)
        return F.resize(images, [256, 256], antialias=True).reshape(batch, views, 3, 256, 256)
    return state, _normalize_vision(resize(vision)), resize(tactile), actions, padding


def batch_loss(model, batch, cfg):
    state, vision, tactile, actions, padding = prepare_batch(batch, cfg["device"])
    mixed = cfg.get("compute_precision") == "bf16" and state.is_cuda
    with torch.autocast(state.device.type, dtype=torch.bfloat16, enabled=mixed, cache_enabled=False):
        predicted, _, (mu, logvar) = model(state, vision, tactile, actions=actions, is_pad=padding)
    mu, logvar = mu.float(), logvar.float()
    errors = (predicted.float() - actions).abs() * (~padding).unsqueeze(-1)
    kl = (-.5 * (1 + logvar - mu.square() - logvar.exp())).sum(1)
    weight = cfg["model"].get("kl_weight", 10.)
    return errors.mean() + weight * kl.mean()


def initialize_model(cfg, *, restoring=False):
    pretrained = cfg.get("pretrained_path")
    model = build_model(cfg, initialize_backbones=not (pretrained or restoring))
    if pretrained and not restoring:
        from safetensors.torch import load_model
        from policy.checkpoint import load_checkpoint
        source = Path(pretrained).resolve()
        source_cfg = load_checkpoint(source)["config"]
        if source_cfg.get("action_space", "joint") != cfg.get("action_space", "joint"):
            raise ValueError("ACT Tactile fine-tuning requires matching action spaces")
        load_model(model, source / "model.safetensors", strict=True)
        from policy.adapters import on_main_process
        initialization = dict(checkpoint=str(source), source_step=int(source.name) if source.name.isdecimal() else None,
                              additional_steps=cfg["steps"], reinitialized_layers=[],
                              optimizer="new AdamW for fine-tuning")
        on_main_process(lambda: write_json(Path(cfg["output_dir"]) / "initialization.json", initialization))
        print(f"Initialized from {pretrained} for {cfg['steps']} additional steps", flush=True)
    return model


def make_optimizer(model, cfg):
    return torch.optim.AdamW([
        {"params": [p for n, p in model.named_parameters() if "backbone" not in n and p.requires_grad]},
        {"params": [p for n, p in model.named_parameters() if n.startswith("backbones.0") and p.requires_grad],
         "lr": cfg["model"].get("lr_vision_backbone", 1e-5)},
        {"params": [p for n, p in model.named_parameters() if n.startswith("backbones.1") and p.requires_grad],
         "lr": cfg["model"].get("lr_tactile_backbone", 1e-5)},
    ], lr=cfg["learning_rate"], weight_decay=1e-4,
       fused=True if cfg.get("fused_adamw") and cfg["device"].startswith("cuda") else None)


def save_checkpoint(path, model, cfg, manifest, stats, *, training_state=None):
    from safetensors.torch import save_model

    with atomic_checkpoint(path) as staged:
        save_model(model, staged / "model.safetensors")
        np.savez(staged / "normalization.npz", **stats)
        bind_checkpoint(staged, cfg, manifest)
        if training_state is not None:
            torch.save(training_state, staged / "training_state.pt")
    update_last(path)


def train(cfg, manifest, *, resume=False):
    if cfg.get("gpus", 1) > 1:
        from policy.act_tactile.distributed import train as train_distributed
        return train_distributed(cfg, manifest, resume=resume)
    from time import monotonic
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    transformed = single_task_dataset(cfg)
    loader = data_loader(transformed, cfg)
    print(f"Training on {len(manifest['episodes'])} episodes ({len(transformed)} frames)", flush=True)
    model = initialize_model(cfg)
    optimizer = make_optimizer(model, cfg)

    iterator = iter(loader)
    model.train()
    started = monotonic()
    for step in range(1, cfg["steps"] + 1):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch = next(iterator)
        loss = batch_loss(model, batch, cfg)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 50 == 0 or step == 1:
            print(f"step={step} loss={loss.item():.6f} elapsed_seconds={monotonic() - started:.1f}", flush=True)
        if step % cfg["save_freq"] == 0 or step == cfg["steps"]:
            checkpoint = Path(cfg["output_dir"]) / "checkpoints" / f"{step:06d}"
            save_checkpoint(checkpoint, model, cfg, manifest, transformed.stats)


class Inference:
    def __init__(self, cfg, checkpoint):
        from safetensors.torch import load_model
        self.cfg = cfg
        self.model = build_model(cfg, initialize_backbones=False)
        load_model(self.model, Path(checkpoint) / "model.safetensors", strict=True)
        self.model.eval()
        with np.load(Path(checkpoint) / "normalization.npz", allow_pickle=False) as data:
            self.stats = {key: data[key] for key in data.files}

    def infer(self, sample):
        tasks = self.cfg["model"].get("task_count", 0)
        state, vision, tactile = inputs(sample, self.stats, byte_resize=bool(tasks))
        if tasks:
            index = sample.get("task_index")
            if not isinstance(index, (int, np.integer)) or not 0 <= index < tasks:
                raise ValueError(f"ACT needs a collection index in [0, {tasks})")
            condition = state.new_zeros(tasks)
            condition[index] = 1
            state = torch.cat((state, condition))
        state, vision, tactile = [value.unsqueeze(0).to(self.cfg["device"]) for value in (state, vision, tactile)]
        predicted, _, _ = self.model(state, vision, tactile)
        return predicted[0].cpu().numpy() * self.stats["action_std"] + self.stats["action_mean"]


def load(cfg, checkpoint):
    return Inference(cfg, checkpoint)

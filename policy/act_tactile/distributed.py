"""Synchronous data-parallel training for the native tactile ACT policy."""
import json
import math
from pathlib import Path
from time import monotonic

import numpy as np
import torch
import torch.distributed as dist
from safetensors.torch import load_model
from torch.nn.parallel import DistributedDataParallel

from benchmark.io import write_json
from policy.adapters import on_main_process
from policy.adapters.act_tactile import (
    batch_loss, initialize_model, make_optimizer, save_checkpoint, single_task_dataset,
)
from policy.checkpoint import update_last

from .data import data_loader


def _save(model, optimizer, cfg, manifest, stats, step, data_start_step, previous):
    device = torch.device(cfg["device"])
    states = [None] * dist.get_world_size()
    dist.all_gather_object(states, dict(cpu=torch.get_rng_state(),
                                       cuda=torch.cuda.get_rng_state(device) if device.type == "cuda" else None))
    path = Path(cfg["output_dir"]) / "checkpoints" / f"{step:06d}"

    def publish():
        training_state = dict(step=step, optimizer=optimizer.state_dict(), rng=states,
                              data_start_step=data_start_step)
        save_checkpoint(path, model, cfg, manifest, stats, training_state=training_state)
        # The new atomic checkpoint now covers recovery. Keep all saved policy weights.
        if previous is not None:
            (previous / "training_state.pt").unlink(missing_ok=True)

    on_main_process(publish)
    return path


def train(cfg, manifest, *, resume=False):
    if not dist.is_initialized() or dist.get_world_size() != cfg["gpus"]:
        raise ValueError("Launch ACT with one torchrun process per configured GPU")
    rank, world = dist.get_rank(), dist.get_world_size()
    device = torch.device(cfg["device"])
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.set_float32_matmul_precision("highest")
    transformed = single_task_dataset(cfg)
    training = data_loader(transformed, cfg, distributed=True)
    if len(training) == 0:
        raise ValueError("Training data must contain at least one global batch")
    output = Path(cfg["output_dir"])
    if rank == 0:
        print(f"Training on {len(manifest['episodes'])} episodes ({len(transformed)} frames)", flush=True)

    checkpoints = output / "checkpoints"
    saved = sorted(p.parent for p in checkpoints.glob("[0-9]*/training_state.pt")) if resume else []
    previous = saved[-1] if saved else None
    state = None
    if resume:
        if previous is None:
            raise ValueError("ACT Tactile optimizer recovery state is missing")
        state = torch.load(previous / "training_state.pt", map_location="cpu", mmap=True, weights_only=True)
        if "data_start_step" not in state:
            raise ValueError("ACT Tactile optimizer resume requires a full-dataset checkpoint. "
                             "Use pretrained_path to initialize a new run from these weights.")
        saved_config = json.loads((previous / "train_config.json").read_text())
        if saved_config["training_provenance"] != manifest["training_provenance"]:
            raise ValueError("ACT Tactile optimizer resume requires the same complete training dataset")
        if len(state["rng"]) != world or int(previous.name) != state["step"]:
            raise ValueError("ACT checkpoint step or world size changed")
    model = initialize_model(cfg, restoring=previous is not None)
    if previous is not None:
        load_model(model, previous / "model.safetensors", strict=True)
    # ACT supervises action reconstruction and KL. The optional padding classifier has no loss.
    model.is_pad_head.requires_grad_(False)
    distributed = DistributedDataParallel(model, device_ids=[device.index] if device.type == "cuda" else None,
                                         gradient_as_bucket_view=True)
    optimizer = make_optimizer(model, cfg)
    start = data_start_step = 0
    torch.manual_seed(cfg["seed"] + rank)
    if state is not None:
        optimizer.load_state_dict(state["optimizer"])
        start = state["step"]
        data_start_step = state["data_start_step"]
        torch.set_rng_state(state["rng"][rank]["cpu"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["rng"][rank]["cuda"], device)
        del state
        on_main_process(lambda: update_last(previous))
    epoch, consumed = divmod(start - data_start_step, len(training))
    training.sampler.set_epoch(epoch)
    iterator = iter(training)
    for _ in range(consumed):
        next(iterator)
    started = monotonic()
    distributed.train()

    for step in range(start + 1, cfg["steps"] + 1):
        if step > start + 1 and (step - data_start_step - 1) % len(training) == 0:
            epoch += 1
            training.sampler.set_epoch(epoch)
            iterator = iter(training)
        batch = next(iterator)
        optimizer.zero_grad(set_to_none=True)
        loss = batch_loss(distributed, batch, cfg)
        loss.backward()
        optimizer.step()
        report_progress = step == 1 or step % 50 == 0 or step == cfg["steps"]
        if report_progress:
            mean = loss.detach().clone()
            dist.all_reduce(mean)
            value = mean.item() / world
            if not math.isfinite(value):
                raise FloatingPointError(f"Nonfinite ACT loss at step {step}")
            if rank == 0:
                print(f"step={step} loss={value:.6f} elapsed_seconds={monotonic()-started:.1f}", flush=True)
        if step % cfg["save_freq"] == 0 or step == cfg["steps"]:
            previous = _save(model, optimizer, cfg, manifest, transformed.stats, step, data_start_step, previous)
        if rank == 0 and report_progress:
            write_json(output / "progress.json", dict(step=step, target=cfg["steps"], loss=value))
    if rank == 0:
        write_json(output / "complete.json", dict(steps=cfg["steps"], training_episodes=len(manifest["episodes"]),
                   global_batch=cfg["batch_size"], world_size=world))

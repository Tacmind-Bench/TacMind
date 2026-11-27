"""Train and connect tactile adaptation, VTLA policy and optional Tac-FRS stages."""

import json
import os
from pathlib import Path
import shutil
from types import SimpleNamespace

from policy.adapters import on_main_process
from policy.checkpoint import bind_checkpoint
from policy.tacmind0.data import export_jsonl
from policy.tacmind0.experiment import build_experiment
from policy.tacmind0.representation import (
    require_training_checkpoints,
    require_weights,
    write_contract,
)


def train_policy(cfg, manifest, data, tactile):
    from transformers import TrainerCallback

    checkpoint = require_training_checkpoints(
        cfg["pretrained_path"], Path(cfg["output_dir"]) / "policy"
    )
    if checkpoint is None:
        if tactile is not None:
            require_weights(tactile)
        else:
            require_weights(cfg["model"]["world_weights"])
            require_weights(cfg["model"]["resources"])
    exp = build_experiment(cfg, data=data, tactile=tactile)

    def bind(path):
        shutil.copy2(
            exp.data_config.norm_stats_path(exp.model_config.chunk_size), path / "norm_stats.json"
        )
        exp.processor.save_pretrained(path)
        bind_checkpoint(path, cfg, manifest)

    class BindingCallback(TrainerCallback):
        def on_save(self, args, state, control, **kwargs):
            if state.is_world_process_zero:
                bind(Path(args.output_dir) / f"checkpoint-{state.global_step}")

    exp.train(
        callbacks=(BindingCallback(),), resume_from_checkpoint=checkpoint,
        normalization_workers=cfg["num_workers"],
    )
    result = Path(exp.trainer_config.output_dir)
    on_main_process(lambda: bind(result))
    return result


def train_tactile(cfg, data):
    """Adapt the world model on the prepared episodes."""
    from tacmind0.tactile.finetune import run

    model = cfg["model"]
    output = Path(cfg["output_dir"])
    require_weights(model["resources"])
    require_weights(model["world_weights"])

    args = SimpleNamespace(
        jsonl_dir=data,
        image_dir=cfg["prepared_root"],
        output_dir=output / "tactile",
        resources=Path(model["resources"]),
        weights=Path(model["world_weights"]),
        resume=None,
        steps=model["tactile_steps"],
        batch_size=model["tactile_batch_size"],
        workers=cfg["num_workers"],
        marker_cache_size=model["marker_cache_size"],
        lr=model["tactile_lr"],
        sigreg_weight=model["sigreg_weight"],
        train_scope=model["train_scope"],
        freeze_batchnorm=True,
        seed=cfg["seed"],
        device=cfg.get("device", "cuda:0"),
    )
    run(args)
    tactile = args.output_dir / f"checkpoint-{args.steps}"
    write_contract(tactile)
    return tactile


def train_frs(cfg, manifest, data, tactile, policy):
    """Train Tac-FRS against the selected policy and its matching world model."""
    from tacmind0.tac_frs import training

    require_weights(tactile)
    require_weights(policy)
    model = cfg["model"]
    output = Path(cfg["output_dir"])

    args = SimpleNamespace(
        policy=policy,
        world_model=tactile,
        jsonl_dir=data,
        image_dir=Path(cfg["prepared_root"]),
        output_dir=output / "frs",
        resume=None,
        steps=model["frs_steps"],
        batch_size=model["frs_batch_size"],
        diffusion_steps=model["diffusion_steps"],
        lr=model["frs_lr"],
        sigreg_weight=model["sigreg_weight"],
        seed=cfg["seed"],
        device=cfg.get("device", "cuda:0"),
        num_workers=cfg["num_workers"],
        checkpoint_steps=True,
        action_attention_backend=None,
        save_every=cfg["save_freq"],
        feature_cache_dir=None,
        precompute_tactile_cache=False,
    )
    # Bind each published checkpoint, including interrupted runs with a saved step.
    training.run(
        args, checkpoint_callback=lambda path: bind_checkpoint(path, cfg, manifest)
    )
    return args.output_dir / f"checkpoint-{args.steps}"


def train(cfg, manifest):
    """Execute the selected stages and record each completed checkpoint."""
    from transformers import set_seed

    model = cfg["model"]
    set_seed(cfg["seed"])
    os.environ.setdefault("WORLD_SIZE", "1")
    stage = model["stage"]
    on_main_process(lambda: export_jsonl(cfg, manifest))
    data = Path(cfg["output_dir"]) / "tacmind0_data"
    results = {}

    def record(name, path):
        results[name] = str(path)
        on_main_process(lambda: (Path(cfg["output_dir"]) / "stages.json").write_text(
            json.dumps(results, indent=2)))

    if stage in ("all", "tactile"):
        tactile = train_tactile(cfg, data)
        record("tactile", tactile)
    else:
        tactile = Path(model["tactile_checkpoint"]) if model.get("tactile_checkpoint") else None
        if stage == "frs" and tactile is None:
            raise ValueError("Tac-FRS requires model.tactile_checkpoint for its world model")

    policy = None
    if stage in ("all", "policy"):
        policy = train_policy(cfg, manifest, data, tactile)
        record("policy", policy)
    if stage == "frs" or (stage == "all" and model["run_frs"]):
        policy = policy or Path(cfg["pretrained_path"])
        record("frs", train_frs(cfg, manifest, data, tactile, policy))

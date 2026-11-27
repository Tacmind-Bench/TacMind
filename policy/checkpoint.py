"""Bind native checkpoints to the data and adapter settings used during optimization."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmark.io import staged_directory as atomic_checkpoint


def update_last(checkpoint):
    """Atomically point last at a completed sibling checkpoint using a relative link."""
    checkpoint = Path(checkpoint)
    with TemporaryDirectory(dir=checkpoint.parent, prefix=".last-") as temporary:
        link = Path(temporary) / "last"
        link.symlink_to(checkpoint.name, target_is_directory=True)
        link.replace(checkpoint.parent / "last")


def bind_checkpoint(path, cfg, manifest):
    from benchmark.io import write_json
    from policy.config import ROOT, interpreter_path
    path = Path(path)
    if cfg["policy_type"] == "tacmind0":
        from policy.tacmind0.representation import validate, write_contract
        validate(manifest, cfg["prepared_root"])
        write_contract(path)
    first = manifest["episodes"][0]
    cfg = {**cfg, "prompt": cfg.get("prompt") or first.get("prompt") or first["prompts"][0]}
    if runtime := cfg.get("runtime_python"):
        python = interpreter_path(runtime)
        if python.is_relative_to(ROOT) and ".." not in python.parts:
            cfg["runtime_python"] = python.relative_to(ROOT).as_posix()
    write_json(path / "train_config.json", {
        "policy": {"type": cfg["policy_type"]}, "dataset": cfg["dataset"],
        "training_provenance": manifest["training_provenance"],
    })
    write_json(path / "tacmind_policy.json", {"config": cfg})


def load_checkpoint(path):
    saved = json.loads((Path(path) / "tacmind_policy.json").read_text())
    cfg = saved["config"]
    kind = cfg["policy_type"]
    if kind == "act_tactile" and cfg.get("action_space", "joint") not in ("joint", "relative_joint"):
        raise ValueError("ACT Tactile requires a joint or relative_joint checkpoint for the 8D joint controller")
    if kind == "tacmind0":
        from policy.tacmind0.representation import require_inference_checkpoint
        require_inference_checkpoint(path)
    return saved

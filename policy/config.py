"""Small, dependency-free configuration shared across isolated policy environments."""
import json
import os
from copy import deepcopy
from pathlib import Path

from policy import EXTERNAL_TYPES

ROOT = Path(__file__).resolve().parents[1]


def worker_environment():
    """Keep Isaac's Python/library overlays out of isolated policy processes."""
    return {key: value for key, value in os.environ.items()
            if key not in ("PYTHONPATH", "PYTHONHOME", "LD_LIBRARY_PATH")}


def resolve(value):
    path = Path(value).expanduser()
    return (path if path.is_absolute() else ROOT / path).resolve()


def interpreter_path(value):
    """Keep venv/uv interpreter symlinks: resolving them changes sys.prefix."""
    path = Path(value).expanduser()
    return path if path.is_absolute() else ROOT / path


def inference_interpreter(config, override=None):
    """Select the local model environment before starting an inference worker."""
    value = config.get("runtime_python") if override is None else override
    if not value:
        raise ValueError("Pass --policy-python with the Python executable for the model environment")
    path = interpreter_path(value)
    if not path.is_file() or not os.access(path, os.X_OK):
        raise ValueError(f"Cannot execute model Python at {path}. Pass --policy-python with a local executable.")
    return path


def require_full_training_dataset(episodes):
    if episodes is not None:
        raise ValueError("Training uses every episode in the dataset. Remove dataset.episodes.")


def normalize_config(config, *, stage="train"):
    """Resolve paths and recipe defaults without mutating the caller's data."""
    kind = config.get("policy_type")
    if kind not in EXTERNAL_TYPES:
        raise ValueError(f"Unsupported native policy: {kind!r}")
    cfg = deepcopy(config)
    if "dataset" not in cfg and stage == "train":
        manifest = json.loads((resolve(cfg["prepared_root"]) / "manifest.json").read_text())
        cfg["dataset"] = manifest["dataset"]
        cfg.setdefault("prompt", manifest.get("prompt"))
    cfg["dataset"] = dict(cfg["dataset"], root=str(resolve(cfg["dataset"]["root"])))
    require_full_training_dataset(cfg["dataset"].pop("episodes", None))
    cfg.setdefault("prepared_root", str(Path(cfg["dataset"]["root"]) / "policy_exports" / kind))
    cfg["prepared_root"] = str(resolve(cfg["prepared_root"]))
    if kind == "act_tactile" and cfg["dataset"].get("format") in ("native_hdf5", "native_hdf5_multitask"):
        raise ValueError("ACT Tactile training uses LeRobot. Convert HDF5 recordings with tacmind learning convert.")
    if stage == "prepare":
        return cfg
    # The shipped templates are the single source of native recipe defaults.
    template = json.loads((ROOT / "policy/configs" / f"{kind}.json").read_text())
    locations = {"policy_type", "dataset", "prepared_root", "output_dir", "runtime_python", "pretrained_path"}
    defaults = {key: value for key, value in template.items() if key not in locations}
    defaults.setdefault("device", "cuda:0")
    defaults.setdefault("model", {})
    defaults.setdefault("gpus", 1)
    defaults.setdefault("n_action_steps", cfg.get("chunk_size", defaults["chunk_size"]))
    if kind == "act_tactile" and cfg.get("temporal_ensemble_coeff", defaults["temporal_ensemble_coeff"]) is not None:
        defaults["n_action_steps"] = 1
    for key in ("model", "optimizer", "lr_schedule"):
        if key in defaults:
            cfg[key] = {**defaults[key], **cfg.get(key, {})}
    if "recipe" in defaults:
        supplied = cfg.get("recipe", {})
        unknown = supplied.keys() - defaults["recipe"].keys()
        if unknown:
            raise ValueError(f"Unknown recipe sections: {unknown}")
        cfg["recipe"] = {section: {**values, **supplied.get(section, {})}
                         for section, values in defaults["recipe"].items()}
    cfg = {**defaults, **cfg}
    if type(cfg["gpus"]) is not int or cfg["gpus"] < 1:
        raise ValueError("gpus must be a positive integer")
    if cfg["gpus"] > 1 and cfg["device"].startswith("cuda"):
        # torchrun assigns one visible device per local rank. Save the rank-zero device.
        cfg["device"] = "cuda:0"
    if kind in ("openpi", "n0-vtla", "act_tactile") and cfg["batch_size"] % cfg["gpus"]:
        raise ValueError("gpus must divide the global batch_size")
    if kind == "openpi" and cfg["joint_action_mode"] not in ("relative", "absolute"):
        raise ValueError("OpenPi joint_action_mode must be relative or absolute")
    if kind == "n0-vtla" and cfg["joint_action_mode"] != "relative":
        raise ValueError("N0-VTLA uses native relative joint actions")
    if kind == "n0-vtla" and cfg.get("temporal_ensemble_coeff") is not None:
        raise ValueError("N0-VTLA executes its saved action prefix without TA; remove temporal_ensemble_coeff")
    if kind == "act_tactile":
        if cfg.get("action_space", "joint") not in ("joint", "relative_joint"):
            raise ValueError("ACT Tactile training requires joint or relative_joint actions")
        if cfg["model"].get("task_count"):
            raise ValueError("ACT Tactile training requires a single collection")
    cfg["output_dir"] = str(resolve(cfg["output_dir"]))
    cfg["runtime_python"] = str(interpreter_path(cfg["runtime_python"]))
    if cfg.get("pretrained_path"):
        cfg["pretrained_path"] = str(resolve(cfg["pretrained_path"]))
    if kind == "act_tactile" and cfg["model"].get("tactile_ckpt"):
        cfg["model"]["tactile_ckpt"] = str(resolve(cfg["model"]["tactile_ckpt"]))
    if kind == "tacmind0":
        from policy.tacmind0.config import normalize_model
        cfg["model"] = normalize_model(cfg["model"])
        if cfg["gpus"] > 1 and cfg["model"]["stage"] != "policy":
            raise ValueError("TacMind-0 multi-GPU entry requires model.stage=policy; use gpus=1 for other stages")
    return cfg


def cameras(policy_type):
    return ("agentview", "wristview", "gsmini_left", "gsmini_right") if policy_type in (
        "act_tactile", "n0-vtla") else ("agentview", "wristview")



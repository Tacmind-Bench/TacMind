"""Require the Deformation representation at TacMind-0 data and weight boundaries."""
import json
from pathlib import Path

from benchmark.contracts import (
    DEFORMATION_REPRESENTATION as TACTILE_INPUT,
    DEFORMATION_VIEWS as VIEWS,
)


def validate(record, source):
    if record.get("tactile_input") != TACTILE_INPUT:
        raise ValueError(
            f"TacMind-0 requires {TACTILE_INPUT}: {source}. "
            "Rebuild data from the original HDF5 with include_deformation=true and use "
            "weights trained on Deformation; marker-only or unverified artifacts are incompatible."
        )


def require_dataset(root, *, require_lineage=False):
    """Validate each distinct metadata file and return the lineage when available."""
    root = Path(root)
    info = json.loads((root / "meta/info.json").read_text())
    missing = [name for name in VIEWS if f"observation.images.{name}" not in info["features"]]
    if missing:
        raise ValueError(f"Missing Deformation images {missing}: {root}. "
                         "Convert the original HDF5 with include_deformation=true into a new dataset.")
    lineage = root / "tacmind_lineage.json"
    records = [path for path in (root / "conversion_metadata.json", lineage) if path.is_file()]
    if len(records) == 2 and records[0].samefile(lineage):
        records = records[:1]
    metadata = {}
    for path in records:
        metadata = json.loads(path.read_text())
        validate(metadata, path)
    if not records:
        validate(metadata, root)
    if require_lineage and not lineage.is_file():
        raise FileNotFoundError(lineage)
    return metadata


def require_weights(path):
    path = Path(path)
    contract = (path if path.is_dir() else path.parent) / "tactile_input.json"
    validate(json.loads(contract.read_text()) if contract.is_file() else {}, contract)


def require_training_checkpoints(base, checkpoint_directory):
    """Validate the checkpoint selected for training and return the resume path."""
    from transformers.trainer_utils import get_last_checkpoint

    output = Path(checkpoint_directory)
    latest = get_last_checkpoint(str(output)) if output.is_dir() else None
    if latest is not None:
        require_weights(latest)
        return latest
    base = Path(base)
    config = base / "config.json"
    if (
        config.is_file()
        and json.loads(config.read_text()).get("tactile_config") is not None
    ):
        require_weights(base)


def require_inference_checkpoint(path):
    """Validate the tactile representation and action settings before inference."""
    root = Path(path)
    root = root if root.is_dir() else root.parent
    config = root / "config.json"
    tactile = (json.loads(config.read_text()).get("tactile_config") or {}) if config.is_file() else {}
    if tactile.get("action_encoding") is not None:
        raise ValueError(f"Unsupported TacMind-0 checkpoint action encoding: {config}")
    norm = root / "norm_stats.json"
    if norm.is_file() and json.loads(norm.read_text()).get("tacmind_action_encoding") is not None:
        raise ValueError(f"Unsupported TacMind-0 action normalization: {norm}")
    frs = root / "tac_frs.json"
    if frs.is_file():
        metadata = json.loads(frs.read_text())
        if metadata.get("runtime_adapter") is not None:
            raise ValueError(f"Unsupported Tac-FRS checkpoint runtime adapter: {frs}")
        if "input_normalization" in (metadata.get("action_bridge") or {}):
            raise ValueError(f"Unsupported Tac-FRS action bridge input normalization: {frs}")
    require_weights(root)


def write_contract(directory):
    path = Path(directory) / "tactile_input.json"
    if path.is_file():
        validate(json.loads(path.read_text()), path)
    path.write_text(json.dumps({"tactile_input": TACTILE_INPUT}, indent=2) + "\n")

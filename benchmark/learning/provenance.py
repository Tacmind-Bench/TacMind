"""Keep dataset metadata with training outputs for later evaluation."""

from collections import Counter
import json
from pathlib import Path

from benchmark.catalog import ROOT


def validate_frame_schemas(recordings):
    """A training dataset shares one control interval and one ordered set of joint columns."""
    reference = None
    for source, contract in recordings:
        if contract is None:
            raise ValueError(f"Missing recording contract for {source}")
        try:
            joint = contract["joint_action"]
            schema = {"control_dt": contract["control_dt"], "state_names": joint["state_names"],
                      "arm_joint_names": joint["arm_joint_names"]}
        except KeyError as exc:
            raise ValueError(f"Missing {exc.args[0]} in recording contract for {source}") from exc
        if reference is None:
            reference = schema
        for field, actual in schema.items():
            if actual != reference[field]:
                raise ValueError(f"Incompatible {field} in {source}: {actual} vs {reference[field]}")


def select_collection(metadata, collection_index=0):
    """Select the collection whose recorded camera and controller settings the policy used."""
    if "tasks" in metadata:
        for task in metadata["tasks"]:
            if task["collection_index"] == collection_index:
                return task
    elif collection_index == 0 and "suite" in metadata and "task_id" in metadata:
        return {**metadata, "collection_index": 0}
    raise ValueError(f"Checkpoint has no collection with index {collection_index}")


def selected_collection_episodes(dataset, collection_index):
    """Iterate over the collection's selected demonstration rows in training order."""
    rows = dataset["metadata"].get("episodes", ())
    indices = dataset.get("episodes")
    selected = rows if indices is None else (rows[i] for i in indices)
    return (row for row in selected if row.get("collection_index", 0) == collection_index)


def _check_seed(seed, requested, source):
    if type(seed) is not int:
        raise ValueError(f"Missing demonstration seed for {source}")
    if seed in requested:
        raise ValueError(f"Evaluation seed {seed} was recorded for {source}")


def _check_dataset_seeds(metadata, identity, requested, source) -> set:
    # Keep unknown identities in the exclusion set. Only a known different task can reuse a seed.
    collections = {task.get("collection_index", 0): (task.get("suite"), task.get("task_id"))
                   for task in metadata.get("tasks", [metadata])}
    episodes = metadata.get("episodes")
    if not episodes:
        raise ValueError(f"Missing demonstration episodes in {source}")
    matching = set()
    for row in episodes:
        index = row.get("collection_index", 0)
        row_identity = collections.get(index, (None, None))
        if None in row_identity or row_identity == identity:
            _check_seed(row.get("seed"), requested, f"collection {index} in {source}")
            matching.add(index)
    return matching


def _check_plan_seeds(checkpoint, identity, requested):
    # Earlier co-training checkpoints embed the whole corpus in their binding. Its statistics
    # also include the offline validation split, so exclude every recorded task seed.
    binding = checkpoint / "multitask.json"
    plan = json.loads(binding.read_text()).get("plan", {}) if binding.is_file() else {}
    if not plan.get("tasks"):
        raise ValueError(f"Cannot verify held-out seeds: missing episode provenance in {checkpoint}")
    matching = set()
    for task in plan["tasks"]:
        key = (task.get("display_suite", task.get("suite")), task.get("display_task_id", task.get("task_id")))
        if None not in key and key != identity:
            continue
        recorded = task.get("metadata", {}).get("seeds")
        if not recorded:
            raise ValueError(f"Cannot verify held-out seeds: missing recorded seeds for {key} in {checkpoint}")
        for seed in recorded:
            _check_seed(seed, requested, f"{key} in parent checkpoint {checkpoint}")
        matching.add(task["task_index"])
    return matching


def _parent_references(config, indexes):
    policy = config.get("policy", {})
    if policy.get("type") in {"act", "diffusion"} and policy.get("pretrained_path"):
        yield policy["pretrained_path"], None
    if "contact_refit" in config:
        refit = config["contact_refit"]
        heads = refit.get("task_specific_heads", {})
        for source in [refit, *(heads[str(i)] for i in indexes if str(i) in heads)]:
            yield source.get("initial_checkpoint") or source.get("source"), source.get("initial_weights_sha256")


def check_held_out_seeds(training, task, requested, *, checkpoint=None, relocated_parents=()):
    """Exclude recorded scenes from the current dataset and each contributing checkpoint."""
    identity = task["suite"], task["task_id"]
    moved = {Path(old).expanduser().resolve(): Path(new).expanduser().resolve() for old, new in relocated_parents}
    checked = set()
    active = set()

    def check(config, directory):
        if directory in active:
            raise ValueError(f"Circular checkpoint ancestry at {directory}")
        active.add(directory)
        metadata = config.get("training_provenance", {}).get("dataset", {}).get("metadata")
        if metadata is None:
            indexes = _check_plan_seeds(directory, identity, requested)
        else:
            indexes = _check_dataset_seeds(metadata, identity, requested, directory)
        for path, digest in _parent_references(config, indexes):
            if not path:
                raise ValueError(f"Cannot verify held-out seeds: missing refit parent in {directory}")
            original = (directory / Path(path).expanduser()).resolve()
            parent = moved.get(original, original)
            if original in moved and digest:
                from benchmark.io import file_sha256
                weights = parent / "model.safetensors"
                if not weights.is_file() or file_sha256(weights) != digest:
                    raise ValueError(f"Relocated parent weights do not match the refit checkpoint: {parent}")
            if parent in checked:
                continue
            config_path = parent / "train_config.json"
            if not config_path.is_file():
                raise ValueError(f"Missing parent checkpoint metadata at {config_path}; "
                                 f"use --relocate-parent {original} NEW_PATH if it moved")
            check(json.loads(config_path.read_text()), parent)
        active.remove(directory)
        checked.add(directory)

    check(training, Path(checkpoint or ".").expanduser().resolve())


def read_recording_contracts(paths) -> tuple[dict | None, list[dict]]:
    """Read the first recording's metadata and group recordings by their settings."""
    import h5py
    from benchmark.contracts import recording_contract

    first = None
    groups = {}
    for path in paths:
        with h5py.File(path, "r") as recording:
            metadata = json.loads(recording["data"].attrs["env_args"])
        if first is None:
            first = metadata
        contract = recording_contract(metadata)
        key = json.dumps(contract, sort_keys=True)
        group = groups.setdefault(key, {"contract": contract, "sources": []})
        group["sources"].append(str(path))
    return first, sorted(groups.values(), key=lambda group: len(group["sources"]), reverse=True)


_LEGACY_TASK_AUTHORING_FIELDS = frozenset((
    "capture_ready", "capture_physics_warmup", "preview_only",
    "preview", "success_fidelity", "migration_status",
))


def _task_definition_for_alignment(task):
    """Compare task snapshots across changes to authoring fields and asset IDs."""
    from benchmark.catalog import canonical_object_type

    fields = {key: value for key, value in task.items()
              if key not in _LEGACY_TASK_AUTHORING_FIELDS}
    if "objects" in fields:
        fields["objects"] = {
            name: {**spec, "type": canonical_object_type(spec["type"])} if "type" in spec else spec
            for name, spec in fields["objects"].items()
        }
    return fields


def matching_recordings(versions, settings):
    """Count selected demonstrations with the given task, camera and controller settings."""
    counts = {"matching_task_definition_episodes": None, "matching_control_and_camera_episodes": None}
    if versions is None:
        return counts
    stage_task = {key: value for key, value in settings["task_definition"].items()
                  if not key.startswith("_eval_")}
    task = _task_definition_for_alignment(stage_task)
    counts["matching_task_definition_episodes"] = sum(
        n for contract, n in versions
        if _task_definition_for_alignment(contract["task_definition"]) == task)
    keys = ("control_dt", "physics_dt", "cameras", "joint_action", "gripper_action")
    if all(key in settings for key in keys):
        counts["matching_control_and_camera_episodes"] = sum(
            n for contract, n in versions if all(contract.get(key) == settings[key] for key in keys))
    return counts


def _collection_alignment(collection, dataset, task):
    """Select a frozen calibration and count selected demonstrations matching the rollout."""
    primary = collection["recording_contract"]
    records = list(selected_collection_episodes(dataset, collection["collection_index"]))
    report = {"selected_episodes": len(records)}
    if "alternate_recording_contracts" in collection:
        origin = "checkpoint"
        contracts = [primary, *collection["alternate_recording_contracts"]]
        default_version = 0 if len(contracts) == 1 else None
        counts = Counter(row.get("recording_version", default_version) for row in records)
        if any(type(index) is not int or not 0 <= index < len(contracts) for index in counts):
            raise ValueError("Selected episode refers to an unknown recording version")
        variants = [(contracts[index], count) for index, count in sorted(counts.items())]
        # Prefer a recorded current task with the largest representation in this selection.
        if variants:
            current = _task_definition_for_alignment(task)
            primary, _ = max(variants, key=lambda v: (
                _task_definition_for_alignment(v[0]["task_definition"]) == current, v[1]))
    else:
        # Older checkpoints retained one header. Local originals can establish coverage,
        # while the saved calibration remains authoritative even after the dataset moves.
        from importlib.util import find_spec
        sources = [row.get("source") for row in records]
        if (not sources or not all(sources) or find_spec("h5py") is None
                or not all((ROOT / path).is_file() for path in sources)):
            report.update(source="checkpoint_snapshot_only", **matching_recordings(None, primary))
            return primary, report, None
        origin = "source_hdf5"
        _, groups = read_recording_contracts(ROOT / path for path in sources)
        variants = [(group["contract"], len(group["sources"])) for group in groups]
    report.update(source=origin, version_counts=sorted((count for _, count in variants), reverse=True),
                  **matching_recordings(variants, {**primary, "task_definition": task}))
    return primary, report, variants


def resolve_collection_task(collection, dataset=None):
    """Use the current catalog task with the cameras, timing and controller from training."""
    from benchmark.catalog import get_task

    contract = collection["recording_contract"]
    suite, task_id = collection["suite"], collection["task_id"]
    task = get_task(suite, task_id)
    alignment = {}
    if dataset is not None:
        contract, summary, versions = _collection_alignment(collection, dataset, task)
        alignment["recording_alignment"] = summary
        alignment["selected_recording_versions"] = versions
    if contract.get("suite", suite) != suite or contract.get("task_id", task_id) != task_id:
        raise ValueError("Recording contract and collection refer to different tasks")
    recorded = contract.get("task_definition") or collection.get("task_definition") or task
    return {**collection, **alignment, "task_definition_source": "current_catalog",
            "instruction": collection.get("instruction") or recorded.get("language_instruction"),
            "recording_contract": {**contract, "suite": suite, "task_id": task_id, "task_definition": task}}


def prepare_dataset_metadata(repo_id, tasks):
    """Validate collection schemas before the writer assigns instruction indices."""
    from benchmark.contracts import ACTION_REPRESENTATION, DATASET_FORMAT

    tasks = [{**task, "collection_index": index} for index, task in enumerate(tasks)]
    if any("recording_contract" in task for task in tasks):
        validate_frame_schemas((f"{repo_id} collection {task['collection_index']}", task.get("recording_contract"))
                               for task in tasks)
    version_maps = [task.pop("recording_version_by_source", None) for task in tasks]

    def build(episodes, *, instruction_indices, **attributes):
        indexed_tasks = [{**task, "task_index": int(instruction_indices[task["instruction"]])} for task in tasks]
        rows = [{**row, "episode_index": index,
                 "task_index": indexed_tasks[row["collection_index"]]["task_index"]}
                for index, row in enumerate(episodes)]
        for row in rows:
            by_source = version_maps[row["collection_index"]]
            if by_source is not None:
                row["recording_version"] = by_source[str((ROOT / row["source"]).resolve())]
            for key in ("source", "manifest"):
                if key in row:
                    path = Path(row[key])
                    if path.is_absolute() and path.is_relative_to(ROOT):
                        row[key] = path.relative_to(ROOT).as_posix()
        return {"format": DATASET_FORMAT, "repo_id": repo_id, "action": ACTION_REPRESENTATION,
                "tasks": indexed_tasks, "episodes": rows, "total_episodes": len(rows),
                "frames": sum(row["frames"] for row in rows), **attributes}

    return build


def write_dataset_metadata(root, metadata):
    """Expose both current consumers through one stored metadata document."""
    from benchmark.io import write_json

    root = Path(root)
    write_json(root / "conversion_metadata.json", metadata)
    (root / "tacmind_lineage.json").symlink_to("conversion_metadata.json")


def checkpoint_metadata(checkpoint):
    checkpoint = Path(checkpoint).expanduser().resolve()
    training = json.loads((checkpoint / "train_config.json").read_text())
    dataset = Path(training["dataset"]["root"]).expanduser()
    dataset = ROOT / dataset
    metadata = training["training_provenance"]["dataset"]["metadata"]
    return training, dataset, metadata


def training_provenance(root):
    root = Path(root)
    metadata = json.loads((root / "conversion_metadata.json").read_text())
    episode_count = len(metadata["episodes"])
    if episode_count == 0:
        raise ValueError(f"No training episode metadata in {root}")
    return {"dataset": {"metadata": metadata, "episodes": list(range(episode_count))}}

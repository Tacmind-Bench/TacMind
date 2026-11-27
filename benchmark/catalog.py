"""Simulator-independent access to the Tac task suites."""

from __future__ import annotations

import json
from copy import deepcopy
from functools import lru_cache
from pathlib import Path

from benchmark import ROOT, SUITE_NAMES

ASSETS = ROOT / "assets"
SUITES = Path(__file__).resolve().parent / "tasks"
ROBOT_ASSET = Path('robots/Franka_gsmini/tacmind.usda')


def _load_suite(directory: str) -> dict[int, dict]:
    """Index definitions by their published IDs, keeping their order in the file."""
    path = SUITES / directory / "tasks.json"
    return {task["task_id"]: task for task in json.loads(path.read_text(encoding="utf-8"))["tasks"]}


_TASKS = {f"tac_{suite}": _load_suite(suite) for suite in SUITE_NAMES}
TASK_IDS = {suite: tuple(tasks) for suite, tasks in _TASKS.items()}
COUNTS = {suite: len(ids) for suite, ids in TASK_IDS.items()}


def _extra_template(task: dict) -> dict | None:
    if task.get("episode_config", {}).get("scene_template") == "extra8":
        return _TASKS["tac_extra"][8]
    return None


@lru_cache(maxsize=sum(COUNTS.values()))
def _read_task(name: str, task_id: int) -> dict:
    """Resolve assets only for the selected task and its shared template."""
    task = _TASKS[name][task_id]
    if name == "tac_extra":
        if template := _extra_template(task):
            from benchmark.tasks.extra.shared_cutting import resolve_task
            return resolve_task(task, _read_task(name, template["task_id"]))
        if not is_extra_scene(task) and not is_tabletop_task(task):
            from benchmark.tasks.extra.visuals import configure_extra_presentation
            # Presentation writes top-level fields and each object's view bounds.
            task = task.copy()
            task["objects"] = {name: spec.copy() for name, spec in task["objects"].items()}
            configure_extra_presentation(task)
    return task


def is_extra_scene(task: dict) -> bool:
    """Identify source-backed scenes within the single Extra catalog."""
    return task.get("reset_contract", {}).get("mode") == "extra_scene"


def is_tabletop_task(task: dict) -> bool:
    """Select the shared desktop strategies independently of the public suite."""
    return task.get("episode_config", {}).get("expert_family") in {
        "tube", "key", "hdmi", "gear", "tactile_reorientation", "tactile_search",
        "tactile_sorting", "tactile_insertion", "tactile_threading"}


def extra_collection_traits(task_id: int) -> tuple[bool, bool]:
    """Return the tabletop and source-backed flags without resolving scene assets."""
    task = _TASKS["tac_extra"][task_id]
    # A variant inherits the template's expert family and declares its own source.
    return is_tabletop_task(_extra_template(task) or task), "source" in task


def is_recognition_task(task: dict) -> bool:
    """Select search/placement goals; Recog also contains other strategy families."""
    return task.get("episode_config", {}).get("expert_family") in {"blind_search", "blind_migrated"}


def recognition_goal(task, *, goals=None):
    """Select the target object's goal from the task or its scoring contract."""
    object_name = task["obj_of_interest"][0]
    goals = task["goals"] if goals is None else goals
    return next(goal for goal in goals if goal["ref_obj"] == object_name)


def candidate_names(task: dict):
    """Enumerate search candidates independently of the requested target."""
    contract = task["reset_contract"]
    if contract["mode"] == "blind_permutation":
        names = tuple(role["object"] for role in contract["roles"].values())
    elif contract["mode"] == "ball_sorting":
        names = tuple(contract[key] for key in ("golf", "table_tennis", "blank"))
    else:
        names = tuple(name for group in contract["exchange_groups"] for name in group)
    return names


def list_tasks(name: str | None = None, *, resolve: bool = True) -> list[dict]:
    """List released tasks in stable order; resolve=False reads only catalog metadata."""
    return deepcopy([_read_task(suite, task_id) if resolve else task
                     for suite in ((name,) if name is not None else _TASKS)
                     for task_id, task in _TASKS[suite].items()])


def get_task_identity(name: str, task_id: int) -> dict:
    """Return one task's public identity without resolving its scene."""
    task = _TASKS[name][task_id]
    return {"suite": name, "task_id": task["task_id"], "task_name": task["task_name"]}


def task_identities(name: str | None = None):
    """Yield public IDs and names in catalog order without loading task assets."""
    for suite in ((name,) if name is not None else _TASKS):
        for task_id in _TASKS[suite]:
            yield get_task_identity(suite, task_id)


def get_task(name: str, task_id: int) -> dict:
    return deepcopy(_read_task(name, task_id))


def canonical_object_type(asset_type: str) -> str:
    """Resolve object IDs retained in recordings and checkpoints."""
    from benchmark.tools.asset_layout import relocate_path

    directory, _, name = relocate_path(f"assets/objects/{asset_type}").rpartition("/")
    return name if directory == "assets/objects" else asset_type


def object_asset(asset_type: str) -> Path:
    """Resolve each asset family to its published entry layer."""
    asset_type = canonical_object_type(asset_type)
    if asset_type.startswith("shared_cutting_"):
        from benchmark.tasks.extra.shared_cutting import food_asset
        return food_asset(asset_type)
    if asset_type in {"pc_ram_module", "pc_ram_socket"}:
        return ASSETS / "objects" / asset_type / f"{asset_type.removeprefix('pc_')}.usda"
    directory = ASSETS / "objects" / asset_type
    filename = f"{asset_type}.usd" if asset_type.startswith("extra_") else "asset.usda"
    return directory / filename


def scene_asset(task: dict) -> Path:
    return ASSETS / "scenes" / task["scene_layout"]

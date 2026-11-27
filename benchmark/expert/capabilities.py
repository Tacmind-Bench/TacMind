"""Backend and task combinations implemented by the expert collectors."""

from __future__ import annotations

from benchmark.catalog import TASK_IDS

REUSABLE_GSMINI_TASK_IDS = {
    "precision": (0, 1, 5), "recog": (0, 4, 5, 8, 9, 10), "dynamic": (4, 6),
    "extra": (),
}


def process_reuse_supported(suite: str, task_id: int) -> bool:
    # Static scenes must retain their session: rebuilding them in the
    # same Kit process can hang after env.close(). Other Dynamic tasks replace
    # their stage between episodes; other suites need a fresh process per seed.
    return (task_id in REUSABLE_GSMINI_TASK_IDS[suite]
            or (suite == "dynamic" and task_id in TASK_IDS["tac_dynamic"]))

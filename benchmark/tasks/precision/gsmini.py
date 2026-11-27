"""Precision collection through the shared tabletop expert strategies."""

from benchmark.catalog import get_task
from benchmark.expert.tabletop import run as collect_tabletop


def run(app, seed, output, task_id=0, *, session=None):
    task = get_task("tac_precision", task_id)
    return collect_tabletop(app, seed, output, task, suite="tac_precision", session=session)

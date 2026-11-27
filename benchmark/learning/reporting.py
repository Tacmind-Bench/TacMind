"""Save evaluation results and execution errors."""
from contextlib import contextmanager

from benchmark.io import write_json


def action_clipping_report(output_dir, seed, actions):
    """Save the original and applied physical targets for each clipped control step."""
    import numpy as np
    import torch

    history = torch.stack(actions).detach().cpu().numpy()
    raw, applied = history[:, 0], history[:, 1]
    excess = np.abs(raw - applied)
    arm, gripper = excess[:, :-1].max(axis=1), excess[:, -1]
    steps = np.flatnonzero((arm > 0) | (gripper > 0))
    report = dict(scope="runner output to applied controller target",
                  clipped_steps=len(steps), arm_steps=int((arm > 0).sum()),
                  gripper_steps=int((gripper > 0).sum()), max_arm_excess_rad=float(arm.max()),
                  max_gripper_excess=float(gripper.max()))
    if len(steps):
        path = output_dir / f"seed{seed:05d}_clipped_actions.npz"
        np.savez_compressed(path, steps=steps + 1, raw_targets=raw[steps], applied_targets=applied[steps])
        report["file"] = str(path)
    return report


@contextmanager
def evaluation_report(report, path):
    """Publish episode progress and final totals from one outcome accumulator."""
    report.update(status="running", episodes=[], episodes_completed=0, successes=0, score_complete=False)

    def record_episode(row):
        report["episodes"].append(row)
        report.pop("current_episode")
        report.update(episodes_completed=len(report["episodes"]),
                      successes=report["successes"] + int(row["success"]))
        report["completed_episode_success_rate"] = report["successes"] / report["episodes_completed"]
        write_json(path, report)

    try:
        yield record_episode
        rows = report["episodes"]
        requested = report["episodes_requested"]
        if requested <= 0 or len(rows) != requested:
            raise ValueError(f"Incomplete evaluation: completed {len(rows)} of {requested} requested episodes")
        report.update(status="completed", success_rate=report["completed_episode_success_rate"],
                      score_complete=True)
    except BaseException as error:
        report.pop("success_rate", None)
        report.update(status="error", score_complete=False,
                      error=f"{type(error).__name__}: {error}")
        raise
    finally:
        write_json(path, report)

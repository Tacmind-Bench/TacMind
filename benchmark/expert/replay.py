"""Replay a recorded episode through the nominal policy evaluator to its last action."""

import argparse
import json
from pathlib import Path
import sys

from benchmark.io import open_recording, write_json


def _full_replay_succeeded(result, steps) -> bool:
    goal = result.get("final_goal")
    return ("replay_mode" not in result and result.get("success") is True
            and isinstance(goal, dict) and goal.get("success") is True
            and result.get("executed_steps") == steps == result.get("recorded_steps"))


def read_joint_recording(path, *, require_verified=False):
    """Read physical joint targets and their pre-action arm positions from one HDF5."""
    from benchmark.contracts import ObservationActionSpec

    with open_recording(path) as (demo, metadata):
        if require_verified:
            certificate = json.loads(demo.attrs.get("open_loop_replay", "{}"))
            if not demo.attrs["success"] or not _full_replay_succeeded(certificate, len(demo["actions"])):
                raise ValueError(f"The source must have passed full open-loop replay in a fresh simulator: {path}")
        targets, measured = ObservationActionSpec.from_env_args(metadata).read_joint_trajectory(demo)
        return metadata, int(demo.attrs["seed"]), targets, measured


def replay(app, path, *, device="cuda:0"):
    from benchmark.contracts import recording_contract
    from benchmark.learning.evaluation_env import PolicyEvaluationSession

    metadata, seed, targets, reference = read_joint_recording(path)
    contract = recording_contract(metadata)
    session = PolicyEvaluationSession.from_recording(app, contract, device=device)
    with session.episode(seed) as (env, action):
        return _replay_trajectory(app, path, session, env, action, contract=contract,
                                  seed=seed, targets=targets, reference=reference)


def _replay_trajectory(app, path, session, env, action, *, contract, seed, targets, reference) -> dict:
    import torch

    from benchmark.backends.gsmini.execution import step_env
    from benchmark.learning.evaluation_env import clip_policy_target, policy_goal_after_step, set_policy_action

    arm = env.action_manager.get_term("arm_action")
    robot = env.scene["robot"]
    arm_joint_ids = [robot.joint_names.index(name) for name in contract["joint_action"]["arm_joint_names"]]
    targets = torch.as_tensor(targets, device=env.device)
    if not torch.allclose(targets, clip_policy_target(targets, arm.position_limits), rtol=0, atol=1e-5):
        raise ValueError("A recorded target exceeds the physical action bounds and cannot be replayed verbatim")
    reference = torch.as_tensor(reference, device=env.device)
    recorded_steps = len(targets)
    monitor, _ = session.start_monitor(env, recorded_steps + 1)
    errors = []
    first_success = None
    for step, (target, measured) in enumerate(zip(targets, reference), 1):
        errors.append((robot.data.joint_pos[0, arm_joint_ids] - measured).abs().max())
        set_policy_action(target[None], action, arm)
        terminated, truncated = step_env(env, app, action, return_termination=True)
        goal = policy_goal_after_step(env, monitor, extra_environment=session.extra_environment)
        if goal["success"] and first_success is None:
            first_success = step
        # Extra reports reached goals as terminations without resetting its scene.
        reached_extra_goal = session.extra_environment and goal["success"]
        interrupted = bool(truncated.any() or (terminated.any() and not reached_extra_goal))
        if interrupted:
            break
    return dict(episode=str(path), seed=seed, suite=session.suite, task_id=contract["task_id"],
                recorded_steps=recorded_steps, executed_steps=step, first_success_step=first_success,
                success=step == recorded_steps and bool(goal["success"]) and not interrupted,
                final_goal=goal, initial_arm_error_rad=errors[0].item(),
                max_arm_error_rad=torch.stack(errors).max().item())


def _verify_fresh_replay(path, device, steps) -> dict:
    import subprocess
    from tempfile import TemporaryDirectory
    from benchmark.tasks.success import GoalNotReached

    with TemporaryDirectory() as directory:
        report = Path(directory) / "replay.json"
        worker = subprocess.run([sys.executable, "-m", "benchmark.expert.replay", str(path.resolve()),
                                 "--report", str(report), "--headless", "--device", device])
        result = json.loads(report.read_text()) if report.exists() else {}
    exitcode = worker.returncode
    result["episode"] = path.name
    if not exitcode and _full_replay_succeeded(result, steps):
        return result

    goal = result.get("final_goal")
    executed = result.get("executed_steps")
    error = f"Open-loop replay failed (exit {exitcode}, executed {executed}/{steps}, final goal {goal})"
    write_json(path.with_suffix(".failure.json"), {"error": error, "replay": result})
    reported_episode = result.get("recorded_steps") == steps and isinstance(goal, dict)
    if exitcode in (0, 1) and reported_episode and result.get("success") is False:
        raise GoalNotReached(error)
    raise RuntimeError(error)


def verify_staged_episode(path, device):
    """Certify a recording only if its last action reaches the goal in a fresh simulator."""
    import h5py

    with h5py.File(path, "r+") as recording:
        demo = recording["data/demo_0"]
        if not demo.attrs["success"]:
            raise ValueError("Cannot verify an unfinished expert recording")
        steps = len(demo["actions"])
        demo.attrs.modify("success", False)
        if "open_loop_replay" in demo.attrs:
            del demo.attrs["open_loop_replay"]
    result = _verify_fresh_replay(path, device, steps)
    with h5py.File(path, "r+") as recording:
        demo = recording["data/demo_0"]
        demo.attrs["open_loop_replay"] = json.dumps(result)
        demo.attrs.modify("success", True)


def main(argv=None):
    from benchmark.backends.gsmini.execution import (
        check_launcher_cli, launch_on_selected_gpu, load_app_launcher, simulation_app,
    )

    arguments = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(prog="tacmind replay", description=__doc__)
    parser.add_argument("episode", type=Path)
    parser.add_argument("--report", type=Path, help="Write the final replay result as JSON.")
    if not check_launcher_cli(parser, arguments):
        return

    launch_on_selected_gpu("benchmark.expert.replay", arguments)
    AppLauncher = load_app_launcher()
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args(arguments)
    args.enable_cameras = True

    with simulation_app(AppLauncher(args)) as app:
        result = replay(app, args.episode, device=args.device)
        if args.report:
            write_json(args.report, result)
        print(json.dumps(result, ensure_ascii=False), flush=True)
        if not result["success"]:
            raise RuntimeError("Recorded actions did not reproduce task success at the final step")


if __name__ == "__main__":
    main()

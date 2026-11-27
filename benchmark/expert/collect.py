"""Collect Tac expert episodes with Franka and GSmini."""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from importlib import import_module
import json
from pathlib import Path
import sys
from time import perf_counter
import traceback

from benchmark import SUITE_NAMES
from benchmark.backends.gsmini.environment import PlanningFailed
from benchmark.expert.capabilities import REUSABLE_GSMINI_TASK_IDS, process_reuse_supported
from benchmark.expert.recordings import (
    PHYSICAL_FAILURE_TYPES, add_recording_options, collected_episode, episode_filename,
    prepare_episode_output, run_recording_worker,
)
from benchmark.io import write_json


def _worker_errors():
    from benchmark.tasks.success import GoalNotReached

    return {error.__name__: error for error in (PlanningFailed, GoalNotReached, RuntimeError)}


def _worker_error_type(error):
    return next((name for name, cls in _worker_errors().items() if isinstance(error, cls)), "RuntimeError")


def _record(app, suite, seed, output, task_id, *, session=None, vision_crf=0):
    from benchmark.backends.gsmini.recording import vision_compression

    with vision_compression(vision_crf):
        import_module(f"benchmark.tasks.{suite}.gsmini").run(app, seed, output, task_id, session=session)


def collect(app, suite: str, seed: int, output: Path, task_id: int, *, session=None, vision_crf: int = 0,
            replay_device="cuda:0") -> dict:
    """Collect a successful episode and publish its tactile views and force arrays."""
    started = perf_counter()
    with collected_episode(output, replay_device=replay_device) as (staged, episode):
        _record(app, suite, seed, staged, task_id, session=session, vision_crf=vision_crf)
    print(f"[TIMING] {suite}/gsmini expert_collection_s={perf_counter() - started:.3f}", flush=True)
    return episode


@contextmanager
def _collection_app(args):
    """Configure recording cameras and own one collector simulator."""
    from benchmark.backends.gsmini.execution import load_app_launcher, simulation_app

    AppLauncher = load_app_launcher()
    if args.camera_resolution is not None:
        from benchmark.scene.cameras import CAMERAS
        for spec in CAMERAS.values():
            spec["resolution"] = tuple(args.camera_resolution)
    started = perf_counter()
    launcher = AppLauncher(args)
    print(f"[TIMING] app_startup_s={perf_counter() - started:.3f}", flush=True)
    with simulation_app(launcher) as app:
        yield app
        shutdown_started = perf_counter()
    print(f"[TIMING] app_shutdown_s={perf_counter() - shutdown_started:.3f}", flush=True)


def _record_worker(args, seed, staged):
    with _collection_app(args) as app:
        try:
            _record(app, args.suite, seed, staged, args.task_id, vision_crf=args.vision_crf)
        except Exception as error:
            diagnostic = staged.with_suffix(".failure.json")
            details = json.loads(diagnostic.read_text()) if diagnostic.exists() else {}
            details.update(error=str(error), error_type=_worker_error_type(error), traceback=traceback.format_exc())
            write_json(diagnostic, details)
            raise


def _collect_isolated(args, seed, output) -> dict:
    """Finish and release one simulator before the next seed or its verifier starts."""
    replay_device = args.device if args.verify_replay else None
    with collected_episode(output, replay_device=replay_device) as (staged, episode):
        exitcode = run_recording_worker(_record_worker, args, seed, staged)
        diagnostic = staged.with_suffix(".failure.json")
        if diagnostic.exists():
            details = json.loads(diagnostic.read_text())
            raise _worker_errors()[details["error_type"]](details["error"])
        if exitcode or not staged.is_file():
            raise RuntimeError(f"Expert recording worker failed (exit {exitcode})")
    return episode


def _sequence_outputs(args) -> Iterator[tuple[int, Path]]:
    yield args.seed, args.output
    for seed in args.additional_seeds:
        yield seed, args.output.parent / episode_filename(args.suite, args.task_id, seed)


def _collect_sequence(app, args) -> dict:
    """Collect distinct seeds and publish each attempt in the worker report."""
    from benchmark.backends.gsmini.environment import GSminiCollectionSession

    report = {"jobs": [], "stop_reason": "attempt_limit"}
    report_path = args.output.with_suffix(".worker.json")
    target = args.success_target
    successes = consecutive_failures = 0
    episode_session = None
    precision_batch = (args.suite, args.task_id) == ("precision", 0) and args.verify_replay
    with ExitStack() as resources:
        for seed, output in _sequence_outputs(args):
            row = {"seed": seed, "output": str(output), "status": "running"}
            report["active_seed"] = seed
            write_json(report_path, report)
            print(f"[EPISODE_START] {seed}", flush=True)
            started = perf_counter()
            try:
                if app is None:
                    episode = _collect_isolated(args, seed, output)
                else:
                    if episode_session is None and args.task_id in REUSABLE_GSMINI_TASK_IDS[args.suite]:
                        episode_session = resources.enter_context(GSminiCollectionSession(args.suite, args.task_id))
                    episode = collect(app, args.suite, seed, output, args.task_id,
                                      session=episode_session, vision_crf=args.vision_crf, replay_device=None)
                row.update(frames=episode["frames"], status="success")
                successes += 1
                consecutive_failures = 0
            except Exception as error:
                error_type = _worker_error_type(error)
                row.update(status="failed", error_type=error_type, error=traceback.format_exc())
                print(row["error"], flush=True)
                if not precision_batch and episode_session is not None:
                    # Rebuilding within Kit can stall. Report the failure before the worker restarts.
                    report["stop_reason"] = "environment_restart"
                elif precision_batch and error_type not in PHYSICAL_FAILURE_TYPES:
                    report["stop_reason"] = "runtime_error"
                consecutive_failures += 1
            row["elapsed_seconds"] = perf_counter() - started
            report["jobs"].append(row)
            report["active_seed"] = None
            if target is not None and successes >= target:
                report["stop_reason"] = "success_target"
            elif not precision_batch and consecutive_failures >= 5:
                report["stop_reason"] = "consecutive_failures"
            write_json(report_path, report)
            print(f"[EPISODE_RESULT] {json.dumps(row)}", flush=True)
            if report["stop_reason"] != "attempt_limit":
                break
    return report


def main(argv=None) -> None:
    from benchmark.backends.gsmini.execution import check_launcher_cli, launch_on_selected_gpu, load_app_launcher
    launch_on_selected_gpu("benchmark.expert.collect", argv)
    arguments = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=SUITE_NAMES, required=True)
    parser.add_argument("--task-id", type=int, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--additional-seeds", type=int, nargs="+", default=(),
                        help="Collect more seeds, reusing the simulator for supported unverified tasks.")
    parser.add_argument("--success-target", type=int,
                        help="Stop a GSmini sequence after this many successful episodes.")
    parser.add_argument("--camera-resolution", type=int, nargs=2, metavar=("WIDTH", "HEIGHT"),
                        help="Override both RGB camera resolutions for this recording.")
    add_recording_options(parser)
    parser.add_argument("--viewport-width", type=int, default=960, dest="width",
                        help="GUI viewport width in pixels (does not change scene camera data).")
    parser.add_argument("--viewport-height", type=int, default=540, dest="height",
                        help="GUI viewport height in pixels (does not change scene camera data).")
    parser.add_argument("--output", type=Path, required=True)
    if not check_launcher_cli(parser, arguments):
        return
    load_app_launcher().add_app_launcher_args(parser)
    args = parser.parse_args(arguments)
    seeds = [args.seed, *args.additional_seeds]
    if len(set(seeds)) != len(seeds):
        parser.error("Collection seeds must be unique to keep episode outputs distinct")
    try:
        for _, output in _sequence_outputs(args):
            prepare_episode_output(output)
    except (ValueError, FileExistsError) as exc:
        parser.error(str(exc))

    args.enable_cameras = True
    if args.verify_replay or (args.additional_seeds and not process_reuse_supported(args.suite, args.task_id)):
        result = _collect_sequence(None, args)
    else:
        with _collection_app(args) as app:
            result = _collect_sequence(app, args)
    reached_target = result["stop_reason"] == "success_target"
    raise SystemExit(0 if reached_target or all(row["status"] == "success" for row in result["jobs"]) else 1)


if __name__ == "__main__":
    main()

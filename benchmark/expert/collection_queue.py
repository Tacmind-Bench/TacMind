"""Collect a resumable set of successful demonstrations for one GSmini task."""

import argparse
from contextlib import ExitStack, contextmanager
import fcntl
import os
from pathlib import Path
import re
import signal
import subprocess
import time

from benchmark.expert.capabilities import process_reuse_supported
from benchmark.expert.collect_parallel import (
    COLLECTION_REPORT_FORMAT, collect_parallel, default_timeout,
    read_collection_report, task_identity, write_collection_report,
)
from benchmark.expert.recordings import PHYSICAL_FAILURE_TYPES, add_recording_options

FAILED_STATUSES = ("failed", "timed_out", "cancelled")
DEFAULT_MAX_ATTEMPTS = 500
SEED_LIMIT = 2**32
_GPU_SELECTOR = re.compile(r"0|[1-9][0-9]*|GPU-[0-9a-fA-F-]+")
_FULL_GPU_UUID = re.compile(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}")


def _select_gpu(gpu):
    """Resolve one physical index or UUID within the caller's visible devices."""
    if not _GPU_SELECTOR.fullmatch(gpu):
        raise ValueError("GPU must be a nonnegative physical index or a GPU UUID/prefix")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    allowed = set() if visible is None else {v.strip() for v in visible.split(",")}
    if not all(_GPU_SELECTOR.fullmatch(value) for value in allowed):
        raise ValueError(f"No selectable GPU in CUDA_VISIBLE_DEVICES={visible!r}")
    unlisted = visible is not None and gpu not in allowed
    if not unlisted and (gpu.isdigit() or _FULL_GPU_UUID.fullmatch(gpu)):
        return gpu
    if unlisted and gpu.isdigit() and all(value.isdigit() for value in allowed):
        raise ValueError(f"GPU {gpu} is outside CUDA_VISIBLE_DEVICES={visible!r}")

    output = subprocess.check_output([
        "nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], text=True, timeout=10)
    inventory = [tuple(part.strip() for part in line.split(",")) for line in output.splitlines()]

    def resolve(value):
        matches = [uuid for index, uuid in inventory if value == index or uuid.startswith(value)]
        if len(matches) != 1:
            raise ValueError(f"Unknown or ambiguous GPU: {value}")
        return matches[0]

    selected = resolve(gpu)
    if unlisted and selected not in {resolve(value) for value in allowed}:
        raise ValueError(f"GPU {gpu} is outside CUDA_VISIBLE_DEVICES={visible!r}")
    return selected


def _physical_rejection(row):
    """Recognize completed physics attempts, never infrastructure or data errors."""
    return row["status"] == "failed" and row["error_type"] in PHYSICAL_FAILURE_TYPES


@contextmanager
def _save_final_status(report, save):
    """Persist the final task state before releasing its lock."""
    try:
        yield
    except KeyboardInterrupt:
        report["status"] = "interrupted"
        raise
    except BaseException as error:
        report.update(status="error", error=repr(error))
        raise
    finally:
        save()


def _check_dynamic_resume(task_id, successes):
    """Keep a resumed conveyor collection on one physical scene and expert configuration."""
    from benchmark.catalog import get_task
    from benchmark.io import open_recording

    expected = get_task("tac_dynamic", task_id)["episode_config"]
    mismatches = []
    for row in successes:
        with open_recording(row["output"]) as (demo, env):
            if (env["suite"] != "tac_dynamic" or env["task_id"] != task_id
                    or int(demo.attrs["seed"]) != row["seed"]):
                raise ValueError(f"Dynamic {task_id} resume identity mismatch in {row['output']}")
            if env["task_definition"]["episode_config"] != expected:
                mismatches.append(row["seed"])
    if mismatches:
        raise ValueError(f"Dynamic {task_id} episode configuration changed for seeds {sorted(mismatches)}. "
                         "Start the updated collection in a separate directory.")


def collect_task(suite, task_id, gpu, output, *, target=100, vision_crf=0, verify_replay=True,
                 seed_start=0, max_attempts=DEFAULT_MAX_ATTEMPTS):
    """Collect until the success target or attempt budget is reached."""
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    with ExitStack() as resources:
        lock = resources.enter_context((output / ".task.lock").open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        previous = signal.signal(signal.SIGTERM, signal.default_int_handler)
        resources.callback(signal.signal, signal.SIGTERM, previous)
        return _collect_task(suite, task_id, gpu, output, target=target,
                             vision_crf=vision_crf, verify_replay=verify_replay,
                             seed_start=seed_start, max_attempts=max_attempts)


def _read_task_report(path, suite, task_id):
    """Check that the saved attempts belong to the task being resumed."""
    report = read_collection_report(path)
    suite_names = (suite, f"tac_{suite}")
    if (report.get("suite", suite) not in suite_names
            or report.get("task_id", task_id) != task_id
            or any(row.get("suite") not in suite_names or row.get("task_id") != task_id for row in report["jobs"])):
        raise ValueError(f"{path}: collection report does not match {suite} task {task_id}. "
                         "Choose a different output directory.")
    return report


def _collect_task(suite, task_id, gpu, output, *, target, vision_crf, verify_replay, seed_start, max_attempts) -> dict:
    """Resume and replenish a task while its output directory is locked."""
    summary = output / "summary.json"
    try:
        report = _read_task_report(summary, suite, task_id)
    except FileNotFoundError:
        report = {"format": COLLECTION_REPORT_FORMAT, "backend": "gsmini",
                  **task_identity(suite, task_id),
                  "jobs": [], "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    rows = {row["seed"]: row for row in report["jobs"]}
    if len(rows) != len(report["jobs"]):
        raise ValueError(f"Duplicate seeds in {summary}")
    worker_seeds = set()
    seed_dirs = sorted(path for path in output.glob("seed*") if path.is_dir())
    for directory in seed_dirs:
        path = directory / "summary.json"
        try:
            worker = _read_task_report(path, suite, task_id)
        except FileNotFoundError:
            continue
        for row in worker["jobs"]:
            if row["status"] in ("running", "queued"):
                raise RuntimeError(f"Unreconciled worker: {path}")
            if row["seed"] in worker_seeds:
                raise ValueError(f"Duplicate seed {row['seed']} across worker reports: {path}")
            worker_seeds.add(row["seed"])
            rows[row["seed"]] = row
    if any(row["status"] in ("running", "queued") for row in rows.values()):
        raise RuntimeError(f"Unreconciled worker: {summary}")
    if suite == "dynamic":
        successes = [row for row in rows.values() if row["status"] == "success"]
        if 0 < len(successes) < target:
            _check_dynamic_resume(task_id, successes)
    directory_seeds = (int(path.name[4:]) for path in seed_dirs if path.name[4:].isdigit())
    seed = max([seed_start - 1, *rows, *directory_seeds]) + 1
    report["jobs"] = [rows[seed] for seed in sorted(rows)]
    report.update(status="running", gpu=gpu, pid=os.getpid(), target=target,
                  seed_start=seed_start, max_attempts=max_attempts,
                  camera_resolution=[448, 448], vision_crf=vision_crf)
    report.pop("reason", None)
    report.pop("error", None)
    size = min(DEFAULT_MAX_ATTEMPTS, max_attempts) if process_reuse_supported(suite, task_id) else 1
    report["episodes_per_worker"] = size

    def save():
        report["success_count"] = sum(row["status"] == "success" for row in report["jobs"])
        report["failed_count"] = sum(row["status"] in FAILED_STATUSES for row in report["jobs"])
        write_collection_report(summary, report)

    consecutive_errors = 0
    timeout = None
    with _save_final_status(report, save):
        save()
        while report["success_count"] < target:
            remaining = max_attempts - len(report["jobs"])
            if remaining <= 0:
                report.update(status="needs_attention", reason=f"{max_attempts} attempts exhausted")
                break
            if seed >= SEED_LIMIT:
                report.update(status="needs_attention", reason="Unsigned 32-bit seed range exhausted")
                break
            count = min(size, remaining, SEED_LIMIT - seed)
            jobs = [{"suite": suite, "task_id": task_id, "seed": value}
                    for value in range(seed, seed + count)]
            if timeout is None:
                # Every batch in this task queue shares a suite, task ID and replay setting.
                timeout = max(900., default_timeout(jobs[:1], verify_replay=verify_replay))
            prior_jobs = report["jobs"]

            def progress(rows):
                report["jobs"] = prior_jobs + rows
                save()

            quota = min(count, target - report["success_count"]) if count > 1 else None
            result = collect_parallel(jobs, output / f"seed{seed:04d}", workers=1, timeout=timeout,
                                      camera_resolution=(448, 448), episodes_per_worker=size,
                                      success_target=quota, progress=progress,
                                      vision_crf=vision_crf, verify_replay=verify_replay)
            for row in result["jobs"]:
                # A worker stops after five misses to rebuild its simulation.
                # Known physical rejections still consume seeds, but should not
                # abort replenishment before the configured attempt budget.
                if row["status"] == "success" or _physical_rejection(row):
                    consecutive_errors = 0
                else:
                    consecutive_errors += 1
            seed = max(row["seed"] for row in result["jobs"]) + 1
            print(f"[PROGRESS] {suite}:{task_id} {report['success_count']}/{target}", flush=True)
            if report["success_count"] < target and consecutive_errors >= 5:
                report.update(status="needs_attention", reason="Five consecutive infrastructure or data failures")
                break
        else:
            report["status"] = "complete"
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", nargs=2, metavar=("SUITE", "TASK_ID"), required=True)
    parser.add_argument("--gpu", required=True, help="Physical GPU index or UUID/prefix within CUDA_VISIBLE_DEVICES")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--target", type=int, default=100)
    parser.add_argument("--seed-start", type=int, default=0, help="First seed for a new collection (default: 0)")
    parser.add_argument("--max-attempts", type=int, default=DEFAULT_MAX_ATTEMPTS,
                        help="Total attempt budget including existing attempts (default: 500)")
    add_recording_options(parser)
    args = parser.parse_args(argv)
    suite, task = args.task
    try:
        task_id = int(task)
    except ValueError:
        parser.error("Task ID must be an integer")
    try:
        gpu = _select_gpu(args.gpu)
    except (ValueError, OSError, subprocess.SubprocessError) as error:
        parser.error(str(error))
    previous = os.environ.get("CUDA_VISIBLE_DEVICES")
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    try:
        report = collect_task(suite, task_id, gpu, args.output, target=args.target,
                              seed_start=args.seed_start, max_attempts=args.max_attempts,
                              vision_crf=args.vision_crf, verify_replay=args.verify_replay)
    except ValueError as error:
        parser.error(str(error))
    finally:
        if previous is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = previous
    raise SystemExit(0 if report["status"] == "complete" else 1)


if __name__ == "__main__":
    main()

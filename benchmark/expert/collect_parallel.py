"""Collect benchmark jobs concurrently in independent simulation processes."""

from __future__ import annotations

from collections import deque
from functools import cache
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

from benchmark import ROOT
from benchmark.backends.gsmini.recording import EPISODE_COMPRESSION
from benchmark.catalog import extra_collection_traits, get_task_identity
from benchmark.expert.capabilities import process_reuse_supported
from benchmark.expert.recordings import (
    COLLECTION_REPORT_FORMAT, episode_filename, episode_from_job, reject_episode,
    write_collection_manifest,
)
from benchmark.io import write_json


DEFAULT_TIMEOUT_SECONDS = 600.
EXTRA_TIMEOUT_SECONDS = 3600.
EXTRA_SCENE_TIMEOUT_SECONDS = 10800.
RESTART_GRACE_SECONDS = 30.


def task_identity(suite, task_id):
    """Resolve a collection CLI task against the current catalog."""
    return get_task_identity(f"tac_{suite}", task_id)


def map_report_paths(rows, convert):
    """Update job file references in place, translating each distinct path once."""
    convert = cache(convert)
    for row in rows:
        for key in ("output", "log", "failed_output"):
            if key in row:
                row[key] = convert(row[key])


def _require_report_format(document, path):
    actual = document.get("format") if isinstance(document, dict) else None
    if actual != COLLECTION_REPORT_FORMAT:
        raise ValueError(f"{path}: expected {COLLECTION_REPORT_FORMAT}, got {actual!r}")


def read_collection_report(path):
    """Resolve v3 launch command references and episode paths."""
    path = Path(path)
    report = json.loads(path.read_text())
    _require_report_format(report, path)
    commands = report.pop("commands", None)
    rows = report.get("jobs")
    if not isinstance(commands, list) or not isinstance(rows, list):
        raise ValueError(f"{path}: expected commands and jobs lists")
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError(f"{path}: expected each job to be an object")
        if "command" in row:
            raise ValueError(f"{path}: job commands must reference the commands table by command_id")
        if "command_id" in row:
            index = row.pop("command_id")
            if type(index) is not int or not 0 <= index < len(commands):
                raise ValueError(f"Invalid command_id {index!r} in {path}")
            row["command"] = commands[index]
    map_report_paths(rows, lambda value: str((path.parent / value).resolve()))
    return report


def write_collection_report(path, report):
    """Save each distinct launch command once and publish per-task manifests."""
    path = Path(path)
    _require_report_format(report, path)
    directory = path.parent
    rows = [job.copy() for job in report["jobs"]]
    map_report_paths(rows, lambda value: os.path.relpath(value, directory))
    tasks = {}
    commands = {}
    command_ids = {}
    for row in rows:
        if "command" in row:
            command = row.pop("command")
            # Jobs in a batch share the same argument list. Hash its contents once.
            identity_key = id(command)
            if identity_key not in command_ids:
                command_ids[identity_key] = commands.setdefault(tuple(command), len(commands))
            row["command_id"] = command_ids[identity_key]
        suite = row["suite"].removeprefix("tac_")
        task = suite, row["task_id"]
        if task not in tasks:
            tasks[task] = ({"suite": f"tac_{suite}", "task_id": row["task_id"]}, [])
        identity, episodes = tasks[task]
        identity["task_name"] = row["task_name"]
        if row["status"] == "success":
            episodes.append(episode_from_job(row, path))
    if not tasks and "suite" in report:
        tasks[(report["suite"].removeprefix("tac_"), report["task_id"])] = (
            {key: report[key] for key in ("suite", "task_id", "task_name")}, [])
    write_json(path, {**report, "commands": list(commands), "jobs": rows})
    for (suite, task_id), (identity, episodes) in tasks.items():
        manifest = directory / ("collection.json" if len(tasks) == 1 else f"{suite}{task_id}.collection.json")
        write_collection_manifest(manifest, identity, episodes)


def default_timeout(jobs, *, verify_replay=True):
    """Allow long rendered Extra scene episodes without changing simulation limits."""
    timeout = DEFAULT_TIMEOUT_SECONDS
    for task_id in {job["task_id"] for job in jobs if job["suite"] == "extra"}:
        tabletop, has_source = extra_collection_traits(task_id)
        if tabletop:
            continue
        task_timeout = EXTRA_SCENE_TIMEOUT_SECONDS if has_source else EXTRA_TIMEOUT_SECONDS
        timeout = max(timeout, task_timeout)
    return 2 * timeout if verify_replay else timeout


def _command(job):
    return [sys.executable, "-u", "-m", "benchmark.expert.collect", "--suite", job["suite"],
            "--task-id", str(job["task_id"]), "--seed", str(job["seed"]),
            "--headless", "--device", "cuda:0", "--output", job["output"]]


_PHYSX_GPU_ERROR = b"PhysX error: GPU "


def _fatal_simulator_error(content):
    for message in (b"Cuda context manager error, simulation will be stopped",
                    b"CUDA error: an illegal memory access was encountered",
                    b"CUDA error: misaligned address"):
        if message in content:
            return message.decode()
    if _PHYSX_GPU_ERROR in content:
        for line in content.splitlines():
            if _PHYSX_GPU_ERROR in line and b"fail to launch" in line:
                return (_PHYSX_GPU_ERROR + line.partition(_PHYSX_GPU_ERROR)[2]).decode(errors="replace")
    return None


class _WorkerProgress:
    """Track the worker's report and the portion of its log already published."""

    def __init__(self, output):
        self.path = Path(output).with_suffix(".worker.json")
        self.version = None
        self.report = None
        self.completed = 0
        self.last_progress = time.monotonic()
        self.restart_requested = False
        self.log_offset = 0
        self.scan_tail = b""
        self.fatal_error = None
        self.saw_physx_error = False

    def refresh(self):
        try:
            stat = self.path.stat()
            version = (stat.st_ino, stat.st_size, stat.st_mtime_ns)
            if version != self.version:
                self.report = json.loads(self.path.read_text())
                self.version = version
        except FileNotFoundError:
            self.version = None
            self.report = None

    def poll(self):
        previous = self.version
        self.refresh()
        if self.version == previous:
            return
        if self.version is None:
            self.restart_requested = False
            return
        worker = self.report
        entries = worker["jobs"]
        self.restart_requested = (worker["stop_reason"] == "environment_restart"
                                  and worker["active_seed"] is None
                                  and bool(entries) and entries[-1]["status"] == "failed")
        if len(entries) > self.completed:
            self.completed = len(entries)
            self.last_progress = time.monotonic()
            return entries

    def save_log(self, output_dir, row, log):
        log.flush()
        end = os.fstat(log.fileno()).st_size
        if self.log_offset == end and row["status"] == "running":
            return self.fatal_error
        with (output_dir / "collection.log").open("ab") as combined:
            combined.write(f"\n=== {Path(row['output']).stem}: {row['status']} ===\n".encode())
            while self.log_offset < end:
                # pread leaves the worker's write offset untouched.
                content = os.pread(log.fileno(), min(64 * 1024, end - self.log_offset), self.log_offset)
                if not content:
                    break
                combined.write(content)
                scan = self.scan_tail + content
                self.fatal_error = self.fatal_error or _fatal_simulator_error(scan)
                # The two parts of a PhysX diagnostic can span multiple chunks.
                self.saw_physx_error = self.saw_physx_error or _PHYSX_GPU_ERROR in scan
                self.scan_tail = scan[-128:]
                self.log_offset += len(content)
            combined.write(b"\n")
        return self.fatal_error

    def seed_diagnostics(self, log):
        log.flush()
        # The worker publishes active_seed before logging an episode start,
        # even when a crash or quota leaves the rest of the batch unreported.
        if (self.report is not None and not self.fatal_error and not self.saw_physx_error
                and self.log_offset == os.fstat(log.fileno()).st_size):
            return None, {}
        log.seek(0)
        current_seed, errors = None, {}
        for line in log:
            if line.startswith(b"[EPISODE_START] "):
                try:
                    current_seed = int(line.split()[1])
                except (ValueError, IndexError):
                    current_seed = None
            if fatal := _fatal_simulator_error(line):
                errors[current_seed] = fatal
        return current_seed, errors


def _stop(process):
    # Kit and any helper processes belong to the worker's own process group.
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass
    # A helper can ignore SIGTERM even if Kit itself has already exited.
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait()


def _reject_job(row, status, error, error_type):
    row.update(status=status, error=error, error_type=error_type)
    if failed := reject_episode(row["output"]):
        row["failed_output"] = failed


def collect_parallel(jobs, output_dir: Path, *, workers: int = 2, timeout: float | None = None,
                     camera_resolution=None,
                     episodes_per_worker: int | None = None,
                     success_target: int | None = None, progress=None, vision_crf: int = 0,
                     verify_replay: bool = True) -> dict:
    requested_jobs = jobs
    jobs, task_names = [], {}
    for job in requested_jobs:
        key = (job["suite"], job["task_id"])
        if key not in task_names:
            task_names[key] = task_identity(*key)["task_name"]
        jobs.append(dict(suite=job["suite"], task_id=job["task_id"], seed=job["seed"],
                         task_name=task_names[key]))
    if len({(job["suite"], job["task_id"], job["seed"]) for job in jobs}) != len(jobs):
        raise ValueError("Duplicate jobs would write to the same episode output")
    if jobs and workers < 1:
        raise ValueError("Nonempty collection requires at least one worker")
    if timeout is None:
        timeout = default_timeout(jobs, verify_replay=verify_replay)
    if episodes_per_worker is None:
        episodes_per_worker = (max(len(jobs), 1)
                               if all(process_reuse_supported(*key) for key in task_names) else 1)
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True)  # An exclusive run directory prevents overwrites and collisions.
    started = time.monotonic()
    report = {"format": COLLECTION_REPORT_FORMAT,
              "backend": "gsmini", "workers": workers, "timeout_seconds": timeout,
              "compression": EPISODE_COMPRESSION, "vision_crf": vision_crf,
              "episodes_per_worker": episodes_per_worker, "jobs": jobs}
    report["timeout_scope"] = "episode"
    if success_target is not None:
        report["success_target"] = success_target
    for job in jobs:
        job.update(status="queued", log=str(output_dir / "collection.log"),
                   output=str(output_dir / episode_filename(job["suite"], job["task_id"], job["seed"])))

    def save():
        report["elapsed_seconds"] = time.monotonic() - started
        write_collection_report(output_dir / "summary.json", report)

    def finish(worker, terminal, *, stop, elapsed=None, fatal_error=None):
        process, log, batch = active[worker]
        if stop:
            _stop(process)
            worker.refresh()  # The worker may publish one last report during shutdown.
        if terminal == "timed_out":
            error, error_type = f"Worker exceeded {timeout:g} seconds", "TimeoutError"
        elif terminal == "cancelled":
            elapsed = time.monotonic() - started - batch[0]["started_seconds"]
            error, error_type = "Worker cancelled", "InterruptedError"
        else:
            error, error_type = f"Worker exited with code {process.returncode}; see collection.log", "RuntimeError"
        if fatal_error:
            error = f"Unrecoverable simulator error: {fatal_error}"
        if worker.report is None:
            records, active_seed = {}, None
            error = f"Worker exited without an episode report: {error}"
        else:
            records = {entry["seed"]: entry for entry in worker.report["jobs"]}
            active_seed = worker.report["active_seed"]
        current_seed, fatal_errors = worker.seed_diagnostics(log)
        missing = {"status": terminal, "error": error, "error_type": error_type, "elapsed_seconds": elapsed}
        for row in batch:
            seed = row["seed"]
            unstarted = (seed not in records and seed not in (active_seed, current_seed)
                         and (bool(records) or row is not batch[0]))
            if unstarted:
                if success_target is not None:
                    # A quota worker leaves unstarted seeds for later attempts.
                    row["status"] = "skipped"
                    continue
                if terminal != "cancelled":
                    row["status"] = "queued"
                    pending.append(row)
                    continue
            entry = records.get(seed, missing)
            if fatal := fatal_errors.get(seed, fatal_errors.get(None)):
                entry = {**entry, "status": "failed", "error": f"Unrecoverable simulator error: {fatal}",
                         "error_type": "RuntimeError"}
            row.update(status=entry["status"], returncode=process.returncode,
                       elapsed_seconds=entry["elapsed_seconds"])
            if row["status"] == "success":
                row["frames"] = entry["frames"]
            else:
                _reject_job(row, entry["status"], entry["error"], entry["error_type"])
            print(f"[DONE] {row['suite']} {row['task_id']} seed={row['seed']}: {row['status']}", flush=True)
        worker.save_log(output_dir, batch[0], log)
        log.close()

    active, pending = {}, deque(jobs)
    environment = {**os.environ, "HEADLESS": "1", "LIVESTREAM": "0"}
    try:
        save()
        while pending or active:
            while pending and len(active) < workers:
                size = min(episodes_per_worker, math.ceil(len(pending) / (workers - len(active))))
                first = pending.popleft()
                batch = [first]
                task = first["suite"], first["task_id"]
                while (len(batch) < size and pending
                       and (pending[0]["suite"], pending[0]["task_id"]) == task):
                    batch.append(pending.popleft())
                log = tempfile.TemporaryFile(mode="w+b")
                worker = _WorkerProgress(first["output"])
                try:
                    command = _command(first)
                    if len(batch) > 1:
                        command += ["--additional-seeds", *(str(row["seed"]) for row in batch[1:])]
                    if success_target is not None:
                        command += ["--success-target", str(success_target)]
                    if camera_resolution is not None:
                        command += ["--camera-resolution", *map(str, camera_resolution)]
                    if vision_crf:
                        command += ["--vision-crf", str(vision_crf)]
                    command.append("--verify-replay" if verify_replay else "--no-verify-replay")
                    process = subprocess.Popen(command, cwd=ROOT, env=environment,
                                               stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                except Exception as error:
                    for row in batch:
                        _reject_job(row, "failed", str(error), "RuntimeError")
                    worker.save_log(output_dir, first, log)
                    log.close()
                else:
                    for row in batch:
                        row.update(status="running", pid=process.pid, command=command,
                                   started_seconds=time.monotonic() - started)
                    active[worker] = (process, log, batch)
                    print(f"[START] {first['suite']} {first['task_id']} seed={first['seed']}", flush=True)
                if pending or active:
                    save()
            for worker, (process, log, batch) in list(active.items()):
                first = batch[0]
                elapsed = time.monotonic() - started - first["started_seconds"]
                code = process.poll()
                entries = worker.poll()
                if entries and progress is not None:
                    by_seed = {entry["seed"]: entry for entry in entries}
                    progress([{**row, **by_seed[row["seed"]]} for row in batch if row["seed"] in by_seed])
                waiting = time.monotonic() - worker.last_progress
                # The failed attempt is already durable and no episode is in
                # flight. Give Kit a short teardown grace, not another episode.
                restart_due = worker.restart_requested and waiting > RESTART_GRACE_SECONDS
                fatal_error = worker.save_log(output_dir, first, log)
                running = code is None
                can_wait = not fatal_error and not restart_due
                if running and waiting <= timeout and can_wait:
                    continue
                if running and restart_due:
                    print(f"[RESTART] {Path(first['output']).stem}: failed-session teardown exceeded "
                          f"{RESTART_GRACE_SECONDS:g} seconds", flush=True)
                terminal = "timed_out" if running and can_wait else "failed"
                finish(worker, terminal, stop=running, elapsed=elapsed, fatal_error=fatal_error)
                del active[worker]
                if pending or active:
                    save()
            if active:
                time.sleep(0.1)
    finally:
        for worker in active:
            finish(worker, "cancelled", stop=True)
        for row in report["jobs"]:
            if row["status"] == "queued":
                row["status"] = "cancelled"
        report["jobs"] = [row for row in report["jobs"] if row["status"] != "skipped"]
        save()
        if progress is not None:
            progress(report["jobs"])
    return report

"""Publish or reject a collected episode and all of its derived artifacts together."""

from argparse import BooleanOptionalAction
from collections.abc import Iterator
from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil

from benchmark.contracts import COLLECTION_FORMAT
from benchmark.io import open_recording, write_json

COLLECTION_REPORT_FORMAT = "tacmind.collection-report.v3"
PHYSICAL_FAILURE_TYPES = ("PlanningFailed", "GoalNotReached")


def add_recording_options(parser):
    """Register the compression and verification options shared by collectors."""
    parser.add_argument("--vision-crf", type=int, default=0,
                        help="Visual RGB compression from 0 (lossless, default) to 51. "
                             "Use 12 for compact visual RGB. Tactile frames use lossless compression.")
    parser.add_argument("--verify-replay", action=BooleanOptionalAction, default=True,
                        help="Verify every new episode by independent open-loop replay before publishing (default).")


def run_recording_worker(target, *args):
    """Release the recording simulator before the independent verifier starts."""
    from multiprocessing import get_context

    worker = get_context("spawn").Process(target=target, args=args)
    worker.start()
    try:
        worker.join()
    finally:
        if worker.is_alive():
            worker.kill()
            worker.join()
    return worker.exitcode


def episode_filename(suite, task_id, seed):
    return f"{suite}{task_id}_seed{seed:03d}.hdf5"


def episode_paths(output):
    output = Path(output)
    return output.with_suffix(''), output.with_suffix('.collection.json'), output.with_name(f'.{output.name}.pending')


def failed_episode_paths(output):
    failed = Path(output).with_suffix('.hdf5.failed')
    return failed, failed.with_suffix(failed.suffix + '.json')


def prepare_episode_output(output):
    """Require unused attempt paths, including successful and failed artifacts."""
    output = Path(output)
    for path in (output, *episode_paths(output), *failed_episode_paths(output)):
        if path.exists():
            raise FileExistsError(path)
    output.parent.mkdir(parents=True, exist_ok=True)


def write_collection_manifest(path, identity, episodes):
    write_json(path, {'format': COLLECTION_FORMAT, **identity, 'episodes': episodes}, skip_unchanged=True)


def episode_from_job(job, path):
    """Build a portable manifest entry from a successful collector job."""
    try:
        return {"file": job["output"], "seed": job["seed"], "frames": job["frames"]}
    except KeyError as error:
        raise ValueError(f"Successful job is missing {error.args[0]} in {path}") from error


def read_collection_entries(path, *, suite=None, task_id=None) -> list[dict]:
    """Read one task from a collection manifest or a collector report."""
    path = Path(path)
    document = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise ValueError(f"Expected a collection object in {path}")
    version = document.get("format")
    episodes = document.get("episodes")
    jobs = document.get("jobs")
    if version == COLLECTION_FORMAT and isinstance(episodes, list):
        entries = episodes
    elif version == COLLECTION_REPORT_FORMAT and isinstance(jobs, list):
        entries = []
        identities = set()
        suite_name = suite.removeprefix("tac_") if suite is not None else None
        for job in jobs:
            if not isinstance(job, dict) or not isinstance(job.get("status"), str):
                raise ValueError(f"Invalid job in collection report {path}")
            if job["status"] != "success":
                continue
            name = job.get("suite")
            identifier = job.get("task_id")
            if not isinstance(name, str) or type(identifier) is not int:
                raise ValueError(f"Invalid task identity for a successful job in {path}")
            name = name.removeprefix("tac_")
            if (suite_name is not None and suite_name != name) or (task_id is not None and task_id != identifier):
                continue
            identities.add((name, identifier))
            entries.append(episode_from_job(job, path))
        if len(identities) > 1:
            raise ValueError(f"Set suite and task_id to select one task from {path}")
    else:
        raise ValueError(f"Unsupported collection format in {path}: {version!r}. "
                         f"Expected {COLLECTION_FORMAT} or {COLLECTION_REPORT_FORMAT}.")
    if any(
            not isinstance(entry, dict) or not isinstance(entry.get("file"), str) or not entry["file"]
            for entry in entries):
        raise ValueError(f"Invalid recording entries in {path}")
    return entries


def write_episode_manifest(output):
    output = Path(output)
    with open_recording(output) as (demo, env):
        if not demo.attrs["success"]:
            raise ValueError("Cannot publish an unfinished or failed recording")
        identity = {key: env[key] for key in ('suite', 'task_id', 'task_name')}
        episode = dict(file=output.name, seed=int(demo.attrs['seed']), frames=len(demo['actions']))
    write_collection_manifest(output.with_suffix('.collection.json'), identity, [episode])
    return episode


def reject_episode(output) -> str | None:
    """Use the same failure cleanup for worker exceptions and supervisor termination."""
    output = Path(output)
    artifacts, manifest, pending = episode_paths(output)
    failed, failed_diagnostic = failed_episode_paths(output)
    staged = pending / output.name
    recording = output if output.is_file() else staged
    if recording.is_file():
        recording.rename(failed)
    diagnostic = staged.with_suffix('.failure.json')
    if diagnostic.is_file():
        details = json.loads(diagnostic.read_text())
        if failed.is_file():
            details['failed_recording'] = str(failed)
        write_json(failed_diagnostic, details)
    manifest.unlink(missing_ok=True)
    for directory in (artifacts, pending):
        if directory.exists():
            shutil.rmtree(directory)
    return str(failed) if failed.is_file() else None


@contextmanager
def collected_episode(output, *, replay_device="cuda:0") -> Iterator[tuple[Path, dict]]:
    """Yield a staging path and metadata populated after successful publication."""
    from benchmark.backends.gsmini.export import export_episode

    output = Path(output)
    prepare_episode_output(output)
    artifacts, manifest, pending = episode_paths(output)
    pending.mkdir()
    staged = pending / output.name
    published_episode = {}
    try:
        yield staged, published_episode
        if replay_device is not None:
            from benchmark.expert.replay import verify_staged_episode
            verify_staged_episode(staged, replay_device)
        staged_artifacts = pending / 'artifacts'
        episode = write_episode_manifest(staged)
        export_episode(staged, staged_artifacts / 'tactile_export', source_reference=output)
        staged_artifacts.rename(artifacts)
        os.link(staged, output)
        os.link(pending / manifest.name, manifest)
        published_episode.update(episode)
    except BaseException:
        reject_episode(output)
        raise
    finally:
        if pending.exists():
            shutil.rmtree(pending)

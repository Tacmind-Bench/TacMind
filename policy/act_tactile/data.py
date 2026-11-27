"""Prepare ACT Tactile data and build a loader over the complete dataset."""
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np


def data_loader(dataset, cfg, *, distributed=False):
    import torch
    from torch import distributed as dist
    from torch.utils.data import DataLoader, DistributedSampler, RandomSampler

    rank, world = (dist.get_rank(), dist.get_world_size()) if distributed else (0, 1)
    seed = cfg["seed"]
    if distributed:
        sampler = DistributedSampler(dataset, seed=seed, drop_last=True)
    else:
        # Keep sample order independent of the generator used to start workers.
        sampler = RandomSampler(dataset, generator=torch.Generator().manual_seed(seed))
    workers = cfg["num_workers"]
    return DataLoader(
        dataset, batch_size=cfg["batch_size"] // world, sampler=sampler, drop_last=distributed,
        num_workers=workers, persistent_workers=workers > 0,
        multiprocessing_context="spawn" if distributed and workers else None,
        pin_memory=cfg["device"].startswith("cuda"), generator=torch.Generator().manual_seed(seed + rank),
    )


def prepare(cfg):
    import av
    import pyarrow.parquet as pq
    from benchmark.io import staged_directory
    from benchmark.learning.provenance import training_provenance
    from policy.config import cameras
    from policy.data import NPY_IMAGE_STORAGE, write_prepared_manifest

    root, target = Path(cfg["dataset"]["root"]), Path(cfg["prepared_root"])
    with staged_directory(target, allow_empty=True) as staged:
        info = json.loads((root / "meta/info.json").read_text())
        provenance = training_provenance(root)
        metadata = pq.read_table(sorted((root / "meta/episodes").glob("*/*.parquet"))).to_pylist()
        rows = sorted(metadata, key=lambda row: row["episode_index"])
        table = pq.read_table(sorted((root / "data").glob("*/*.parquet")),
                              columns=["observation.state", "action", "episode_index", "frame_index"])
        if len(rows) != info["total_episodes"] or len(table) != sum(row["length"] for row in rows):
            raise ValueError(f"LeRobot frames do not match episode metadata in {root}")
        episode_ids = np.asarray(table["episode_index"])
        frame_ids = np.asarray(table["frame_index"])
        order = np.lexsort((frame_ids, episode_ids))
        sorted_episodes = episode_ids[order]
        states = np.stack(table["observation.state"].to_pylist()).astype(np.float32)
        actions = np.stack(table["action"].to_pylist()).astype(np.float32)
        views = cameras("act_tactile")
        records = []
        for row in rows:
            episode = row["episode_index"]
            start = sorted_episodes.searchsorted(episode)
            stop = sorted_episodes.searchsorted(episode, side="right")
            indices = order[start:stop]
            if len(indices) != row["length"] or not np.array_equal(frame_ids[indices], np.arange(len(indices))):
                raise ValueError(f"Non-contiguous episode frames: {episode}")
            np.savez(staged / f"episode_{episode:06d}.npz", state=states[indices], action=actions[indices])
            (staged / "images" / f"{episode:06d}").mkdir(parents=True, exist_ok=True)
            records.append(dict(index=episode, length=len(indices),
                                prompts=[cfg.get("prompt") or row["tasks"][0]] * len(indices)))

        def decode(view):
            key = f"observation.images.{view}"
            groups = defaultdict(list)
            for row in rows:
                episode = row["episode_index"]
                path = root / info["video_path"].format(video_key=key,
                    chunk_index=row[f"videos/{key}/chunk_index"], file_index=row[f"videos/{key}/file_index"])
                start = round(row[f"videos/{key}/from_timestamp"] * info["fps"])
                groups[path].append((start, episode, row["length"]))
            count = 0
            for path, entries in groups.items():
                pending = deque(sorted(entries))
                written = 0
                with av.open(str(path)) as container:
                    container.streams.video[0].thread_count = 2
                    for frame in container.decode(video=0):
                        if not pending:
                            break
                        start, episode, length = pending[0]
                        position = round(float(frame.time) * info["fps"])
                        if position < start:
                            continue
                        if position != start + written:
                            raise ValueError(f"Video timestamp mismatch: {view} episode={episode} frame={written}")
                        pixels = frame.to_ndarray(format="rgb24")
                        if written == 0:
                            cache = staged / "images" / f"{episode:06d}" / f"{view}.npy"
                            output = np.lib.format.open_memmap(
                                cache, mode="w+", dtype=np.uint8, shape=(length, *pixels.shape))
                        output[written] = pixels
                        written += 1
                        if written == length:
                            output.flush()
                            del output
                            pending.popleft()
                            written = 0
                            count += length
                            print(f"[PREPARE] {view} episode={episode} frames={count}", flush=True)
                if pending:
                    raise ValueError(f"Incomplete video: {path}")

        with ThreadPoolExecutor(max_workers=len(views)) as pool:
            list(pool.map(decode, views))
        write_prepared_manifest(staged / "manifest.json", cfg, cameras=views, episodes=records,
                                training_provenance=provenance,
                                image_storage=NPY_IMAGE_STORAGE)
    return target

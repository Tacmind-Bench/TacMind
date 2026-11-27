"""TacMind-0 input adapter for the lossless GSmini LeRobot v3 dataset."""
import json
from pathlib import Path

import numpy as np

from benchmark.io import file_sha256
from policy.data import native_state
from policy.lerobot_images import LeRobotImages
from policy.tacmind0.representation import VIEWS, require_dataset


def export_index(root, destination):
    """Export native JSONL action records; visual payloads remain in LeRobot."""
    import pyarrow.parquet as pq

    root, destination = Path(root), Path(destination)
    lineage = require_dataset(root, require_lineage=True)
    episodes = lineage["episodes"]
    if not episodes:
        raise ValueError(f"No training episode metadata in {root}")
    tasks = pq.read_table(root / "meta/tasks.parquet").to_pandas()
    task_names = dict(zip(tasks["task_index"].astype(int), tasks.index))
    destination.mkdir(parents=True, exist_ok=False)
    count = 0
    episode = -1
    episode_end = 0
    stream = None
    columns = ["episode_index", "task_index", "observation.state", "action"]
    try:
        for file in sorted((root / "data").rglob("*.parquet")):
            parquet = pq.ParquetFile(file)
            for batch in parquet.iter_batches(batch_size=2048, columns=columns):
                for row in batch.to_pylist():
                    current = int(row["episode_index"])
                    if current != episode:
                        if current != episode + 1 or current >= len(episodes) or count != episode_end:
                            raise ValueError(f"LeRobot frames do not match episode metadata in {root}")
                        if stream is not None:
                            stream.close()
                        episode = current
                        episode_end += episodes[episode]["frames"]
                        stream = (destination / f"episode_{episode:06d}.jsonl").open("w")
                    state = np.asarray(row["observation.state"], dtype=np.float32)
                    action = np.asarray(row["action"], dtype=np.float32)
                    record = {"state": native_state(state).tolist(), "action": action.tolist(),
                              "prompt": task_names[int(row["task_index"])], "is_robot": True,
                              "lerobot_index": count}
                    stream.write(json.dumps(record, separators=(",", ":")) + "\n")
                    count += 1
    finally:
        if stream is not None:
            stream.close()
    if episode != len(episodes) - 1 or count != episode_end:
        raise ValueError(f"LeRobot frames do not match episode metadata in {root}")
    return count


class LeRobotCurrentImages:
    def __init__(self, root):
        self.reader = LeRobotImages(root)

    def __call__(self, data):
        data["images"] = self.reader.get(
            int(data["lerobot_index"]), ("agentview", "wristview")
        )
        return data


class LeRobotTactileHistory:
    def __init__(self, root, cache_size, tactile_cache=None):
        self.frames = None
        if tactile_cache is None:
            from tacmind0.tactile.preprocessing import PreparedMarkerCache

            self.reader = LeRobotImages(root)
            self.prepared = PreparedMarkerCache(cache_size)
        else:
            from policy.tacmind0.tactile_cache import CachedTactileFrames

            self.frames = CachedTactileFrames(tactile_cache, root)

    def __call__(self, data):
        from tacmind0.tactile.preprocessing import history_indices

        indices = [
            json.loads(data["raw_lines"][index])["lerobot_index"]
            for index in history_indices(data["meta_data"]["frame_index"])
        ]
        if self.frames is None:
            history = self.prepared.stack_history(
                indices, lambda index: self.reader.get(index, VIEWS)
            )
        else:
            history = self.frames.history(indices)
        data["tactile_pixel_values"] = history.unsqueeze(0)
        return data


def make_image_transforms(root, cache_size, *, lineage, tactile_cache=None):
    """Build per-dataset tactile and camera transforms."""
    camera_root = Path(lineage.get("camera_root", root))
    if (
        camera_root != Path(root)
        and file_sha256(camera_root / "tacmind_lineage.json")
        != lineage["camera_lineage_sha256"]
    ):
        raise ValueError("Camera companion lineage changed")
    return (
        LeRobotTactileHistory(root, cache_size, tactile_cache),
        LeRobotCurrentImages(camera_root),
    )

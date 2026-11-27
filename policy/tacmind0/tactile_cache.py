"""Disk-backed prepared LeRobot tactile frames, indexed by source row."""

import hashlib
import json
from pathlib import Path

import numpy as np

from benchmark.io import staged_directory
from policy.lerobot_images import LeRobotImages
from policy.tacmind0.representation import VIEWS, require_dataset

_PAIR_SHAPE = (2, 3, 42, 42)


def _metadata(root):
    root = Path(root)
    info = (root / "meta/info.json").read_bytes()
    digest = hashlib.sha256(info)
    digest.update((root / "tacmind_lineage.json").read_bytes())
    for path in sorted((root / "data").rglob("*.parquet")):
        stat = path.stat()
        digest.update(
            f"{path.relative_to(root)}\0{stat.st_size}\0{stat.st_mtime_ns}\0".encode()
        )
    return {
        "version": 1,
        "dataset_fingerprint": digest.hexdigest(),
        "frames": json.loads(info)["total_frames"],
    }


class CachedTactileFrames:
    def __init__(self, directory, root):
        directory = Path(directory)
        metadata = _metadata(root)
        if json.loads((directory / "metadata.json").read_text()) != metadata:
            raise ValueError(
                f"Tactile cache does not match its LeRobot dataset: {directory}"
            )
        self.path = directory / "frames.npy"
        self.shape = (metadata["frames"], *_PAIR_SHAPE)
        self._frames = self._open()

    def _open(self):
        frames = np.load(self.path, mmap_mode="r", allow_pickle=False)
        if frames.shape != self.shape or frames.dtype != np.uint8:
            raise ValueError(f"Invalid prepared tactile frame cache: {self.path}")
        return frames

    def __getstate__(self):
        state = vars(self).copy()
        state["_frames"] = None
        return state

    def history(self, indices):
        import torch

        if min(indices) < 0:
            raise IndexError("LeRobot frame index must be nonnegative")
        if self._frames is None:
            self._frames = self._open()
        # Advanced indexing copies the window, keeping the map read-only.
        frames = torch.from_numpy(self._frames[indices]).transpose(0, 1)
        return frames.to(
            dtype=torch.float32, memory_format=torch.contiguous_format
        ).div_(255.0)


def build_tactile_cache(root, destination):
    """Prepare each stereo frame once and publish the complete memory map."""
    import torch

    from tacmind0.tactile.preprocessing import PreparedMarkerCache

    require_dataset(root, require_lineage=True)
    metadata = _metadata(root)
    count = metadata["frames"]
    with staged_directory(destination) as staged:
        reader = LeRobotImages(root)
        if not reader.ends or reader.ends[-1] != count:
            raise ValueError("LeRobot row count does not match meta/info.json")
        prepare = PreparedMarkerCache(capacity=0)
        frames = np.lib.format.open_memmap(
            staged / "frames.npy",
            mode="w+",
            dtype=np.uint8,
            shape=(count, *_PAIR_SHAPE),
        )
        for start in range(0, count, 128):
            stop = min(start + 128, count)
            pairs = prepare.get_many(
                range(start, stop), lambda index: reader.get(index, VIEWS)
            )
            pixels = torch.stack(pairs).mul_(255.0).round_()
            frames[start:stop] = pixels.to(torch.uint8).numpy()
        frames.flush()
        del frames
        if _metadata(root) != metadata:
            raise ValueError("LeRobot dataset changed during tactile cache preparation")
        (staged / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return count

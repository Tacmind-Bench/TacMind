import json
import os
import random
import sys
from collections import OrderedDict

import megfile
import orjson
from loguru import logger
from torch.utils.data import Dataset
from tqdm import tqdm


class JsonlDataset(Dataset):
    def __init__(
        self,
        jsonl_dir: str,
        transforms=None,
        dataset_name: str | None = None,
        dataset_meta: dict | None = None,
        drop_last_frame: bool = True,
        tail_resample_count: int = 0,
        tail_global_resample_count: int = 0,
        *,
        cache_bytes: int = 0,
    ):
        self.jsonl_dir = jsonl_dir
        self.transforms = transforms
        self.dataset_name = dataset_name
        self.dataset_meta = {} if dataset_meta is None else dataset_meta
        self.drop_last_frame = bool(drop_last_frame)
        self.tail_resample_count = int(tail_resample_count)
        self.tail_global_resample_count = int(tail_global_resample_count)
        if self.tail_resample_count < 0 or self.tail_global_resample_count < 0:
            raise ValueError("tail resample counts must be non-negative")
        self.cache_bytes = cache_bytes
        self._episodes = OrderedDict()
        self._cached_bytes = 0
        self._build_index()

    def __getstate__(self):
        # Spawned workers populate their own caches.
        return {**self.__dict__, "_episodes": OrderedDict(), "_cached_bytes": 0}

    def _build_index(self):
        index_cache = self._get_index_cache(self.jsonl_dir)
        file_to_nsamples = index_cache["data"]

        sample_index = []
        file_to_id = {}
        for file_id, (jsonl_file, num_samples) in enumerate(file_to_nsamples.items()):
            file_to_id[jsonl_file] = file_id
            training_frames = num_samples - int(self.drop_last_frame)
            if training_frames < 1:
                raise ValueError(f"No trainable frames in episode {jsonl_file}")
            sample_index.extend((file_id, frame_index) for frame_index in range(training_frames))
        self.sample_index = sample_index
        self.id_to_jsonl = {v: k for k, v in file_to_id.items()}
        self.total_samples = len(self.sample_index)

    def _get_index_cache(self, jsonl_dir: str) -> dict:
        index_cache_file = os.path.join(jsonl_dir, "index_cache.json")
        if megfile.smart_exists(index_cache_file):
            with megfile.smart_open(index_cache_file, "r") as f:
                return json.load(f)
        return build_index_cache(jsonl_dir)

    def _episode_lines(self, path: str) -> list[str]:
        cached = self._episodes.get(path)
        if cached is not None:
            self._episodes.move_to_end(path)
            return list(cached[0])
        lines = _read_jsonl_lines(path)
        if self.cache_bytes:
            stored = tuple(lines)
            size = sys.getsizeof(stored) + sum(map(sys.getsizeof, stored))
            if size <= self.cache_bytes:
                while self._cached_bytes + size > self.cache_bytes:
                    _, (_, removed) = self._episodes.popitem(last=False)
                    self._cached_bytes -= removed
                self._episodes[path] = stored, size
                self._cached_bytes += size
        return lines

    def __getitem__(self, idx: int) -> dict:
        file_index, frame_index = self.sample_index[idx]
        jsonl_file = self.id_to_jsonl[file_index]
        lines = self._episode_lines(jsonl_file)
        if (
            self.tail_resample_count
            and frame_index >= len(lines) - self.tail_resample_count
        ):
            last_safe_index = len(lines) - self.tail_resample_count - 1
            if last_safe_index < 0:
                raise ValueError(
                    f"Episode {jsonl_file} has {len(lines)} frames, fewer than "
                    f"tail_resample_count={self.tail_resample_count}"
                )
            frame_index = random.randint(0, last_safe_index)
        if (
            self.tail_global_resample_count
            and frame_index >= len(lines) - self.tail_global_resample_count
        ):
            # Match DM05Dataset: after its in-episode final-two-frame retry,
            # samples in the final three frames are retried from the complete
            # dataset. The recursive call intentionally preserves its RNG
            # consumption and permits the retry to come from another episode.
            return self.__getitem__(random.randint(0, len(self) - 1))
        result = orjson.loads(lines[frame_index])
        result["raw_lines"] = lines
        result["meta_data"] = {
            **(self.dataset_meta or {}),
            "frame_index": frame_index,
        }
        if self.transforms is not None:
            result = self.transforms(result)
        return result

    def __len__(self) -> int:
        return self.total_samples


def _read_jsonl_lines(file_path: str) -> list[str]:
    with megfile.smart_open(file_path, "r") as stream:
        return [line for line in stream if line.strip()]


def build_index_cache(jsonl_dir: str) -> dict:
    jsonl_files = []
    if megfile.smart_isdir(jsonl_dir):
        logger.info(f"Building index cache for {jsonl_dir} ...")
        jsonl_files = megfile.smart_glob(os.path.join(jsonl_dir, "**", "*.jsonl"))
    if not jsonl_files:
        raise FileNotFoundError(f"Dataset not found or empty: {jsonl_dir}")

    data = {}
    total_samples = 0
    for jsonl_file in tqdm(jsonl_files, desc="Building index cache"):
        num_lines = len(_read_jsonl_lines(jsonl_file))
        data[jsonl_file] = num_lines
        total_samples += num_lines
    index_cache = {"data": data}
    index_cache_file = os.path.join(jsonl_dir, "index_cache.json")
    with megfile.smart_open(index_cache_file, "w") as f:
        json.dump(index_cache, f, indent=2)
    logger.info(
        f"Index cache written to {index_cache_file} "
        f"({len(jsonl_files)} files, {total_samples} samples)"
    )
    return index_cache

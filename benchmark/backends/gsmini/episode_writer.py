# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Incremental writer for one current-format GSmini episode."""

import importlib.metadata
import json
import math
from datetime import datetime, timezone

import h5py
import hdf5plugin
import numpy as np

from benchmark.backends.gsmini.motion import ARM_LIMIT_MARGIN_RAD
from benchmark.contracts import ObservationActionSpec, VISION_CAMERAS
from benchmark.io.image_storage import RGBWriter
from benchmark.tasks.success import GoalNotReached


def _check_arm_limits(episode, metadata):
    """Check physical bounds and reject sustained motion inside one joint's reserved margin."""
    spec = ObservationActionSpec.from_env_args(metadata)
    targets, measured = spec.read_joint_trajectory(episode)
    lower, upper = np.asarray(metadata["joint_action"]["arm_position_limits"]).T
    window = math.ceil(0.5 / metadata["control_dt"])
    for source, values, tolerance in (("target", targets[:, :-1], 1e-5), ("measurement", measured, 1e-3)):
        margin = np.stack((values - lower, upper - values), axis=-1)
        if not np.all(np.isfinite(margin) & (margin >= -tolerance)):
            raise ValueError(f"Arm {source} is non-finite or outside a joint limit")
        if len(values) >= window:
            hits = np.lib.stride_tricks.sliding_window_view(margin <= ARM_LIMIT_MARGIN_RAD + tolerance, window, axis=0)
            held = np.argwhere(hits.all(axis=-1))
            if len(held):
                frame, joint, side = held[0]
                raise GoalNotReached(f"{spec.arm_joint_names[joint]} {source} at its {('lower', 'upper')[side]} "
                                     f"limit margin for at least 0.5 s starting at frame {frame}")


class StreamingEpisodeWriter:
    """Write stacked CPU tensors and encoded RGB to a single ``demo_0``."""

    def __init__(self, file_path, *, env_args, seed, vision_crf, compression_level):
        self._file = h5py.File(file_path, "x")
        self._datasets = {}
        self._rgb_streams = {}
        self._vision_crf = vision_crf
        try:
            self._compression_options = dict(hdf5plugin.Zstd(clevel=compression_level), shuffle=True)
            self._data = self._file.create_group("data")
            self._data.attrs.update(total=0, env_args=json.dumps(env_args),
                                    recorded_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))
            for package in ("isaaclab", "isaacsim"):
                try:
                    self._data.attrs[f"{package}_version"] = importlib.metadata.version(package)
                except importlib.metadata.PackageNotFoundError:
                    pass
            self._episode = self._data.create_group("demo_0")
            self._episode.attrs.update(num_samples=0, seed=seed, success=False)
        except Exception:
            self.close()
            raise

    def append_data(self, data):
        for key, value in data.items():
            self._append(self._episode, key, value)
        frames = self._episode["actions"].shape[0]
        self._episode.attrs["num_samples"] = self._data.attrs["total"] = frames
        self._file.flush()

    def _append(self, group, key, value):
        if isinstance(value, dict):
            child = group.require_group(key)
            for name, item in value.items():
                self._append(child, name, item)
            return

        values = value.numpy()
        path = f"{group.name}/{key}"
        if group.name == "/data/demo_0/obs" and key in (*VISION_CAMERAS, "gsmini_left", "gsmini_right"):
            if path not in self._rgb_streams:
                self._rgb_streams[path] = RGBWriter(
                    group, key, values.shape[1:], crf=self._vision_crf if key in VISION_CAMERAS else 0)
            self._rgb_streams[path].append(values)
        elif path in self._datasets:
            dataset = self._datasets[path]
            start = dataset.shape[0]
            dataset.resize(start + len(values), axis=0)
            dataset[start:] = values
        else:
            self._datasets[path] = group.create_dataset(
                key, data=values, maxshape=(None, *values.shape[1:]), chunks=True,
                **self._compression_options)

    def end_episode(self, success):
        self._flush_rgb()
        if success:
            _check_arm_limits(self._episode, json.loads(self._data.attrs["env_args"]))
        self._episode.attrs["success"] = success
        self._file.flush()

    def _flush_rgb(self):
        for stream in self._rgb_streams.values():
            stream.flush()

    def close(self):
        if self._file is None:
            return
        try:
            self._flush_rgb()
        finally:
            self._file.close()
            self._file = None
            self._rgb_streams.clear()
            self._datasets.clear()

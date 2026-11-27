"""Recording adapters and the common official LeRobot dataset writer."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from benchmark.backends.gsmini.markers import deformation_image, marker_image
from benchmark.contracts import (
    DEFORMATION_REPRESENTATION, TACTILE_CAMERAS, VISION_CAMERAS, ObservationActionSpec, resize_rgb,
)
from benchmark.expert.recordings import read_collection_entries
from benchmark.io import open_recording, staged_directory, supervision_start_frame
from benchmark.io.image_storage import RGBSequence, iter_rgb_batches
from benchmark.learning.config import ConversionConfig, validate_episode_count
from benchmark.learning.provenance import (
    prepare_dataset_metadata, read_recording_contracts, validate_frame_schemas, write_dataset_metadata,
)

IMAGE_STATISTICS = "all-frame RGB histograms"


def _image_statistics(histograms, frames) -> dict:
    """Compute pixel moments from exact RGB histograms in LeRobot's [0, 1] units."""
    from PIL import ImageStat

    result = {}
    for key, histogram in histograms.items():
        stats = ImageStat.Stat(histogram.tolist())
        minimum, maximum = zip(*stats.extrema)
        channel_stats = {"min": minimum, "max": maximum, "mean": stats.mean, "std": stats.stddev}
        result[key] = {name: np.asarray(values, dtype=np.float64)[:, None, None] / 255
                       for name, values in channel_stats.items()}
        result[key]["count"] = np.array([frames])
    return result


def _write_image_statistics(dataset, episodes):
    """LeRobot 0.4.4 squares uint8 pixels before casting. Publish corrected moments."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from lerobot.datasets.compute_stats import aggregate_stats
    from lerobot.datasets.utils import write_stats

    for path in dataset.root.glob("meta/episodes/*/*.parquet"):
        table = pq.read_table(path)
        indices = table["episode_index"].to_pylist()
        for key in dataset.meta.camera_keys:
            for stat in episodes[0][key]:
                column = f"stats/{key}/{stat}"
                field = table.schema.field(column)
                values = [episodes[index][key][stat].tolist() for index in indices]
                table = table.set_column(table.schema.get_field_index(column), field, pa.array(values, type=field.type))
        pq.write_table(table, path)
    for key, statistics in aggregate_stats(episodes).items():
        dataset.meta.stats[key].update(statistics)
    write_stats(dataset.meta.stats, dataset.root)


Frame = dict[str, Any]
EpisodeFrames = Iterable[Frame]


@dataclass
class DatasetEpisode:
    frames: EpisodeFrames
    record: dict


def _save_episode(dataset, last_frame):
    if not dataset.meta.video_keys or dataset.episode_buffer["size"] != 1:
        dataset.save_episode(parallel_encoding=False)
        return
    from lerobot.datasets.compute_stats import auto_downsample_height_width, get_feature_stats
    from policy.adapters import temporary_attribute

    # LeRobot 0.4.4 omits video statistics for a single frame. Supply the same
    # per-channel samples before the native writer assembles its Parquet columns.
    encoder = dataset._streaming_encoder
    finish = encoder.finish_episode

    def finish_single_frame():
        results = finish()
        for key, (path, stats) in results.items():
            if stats is None:
                rgb = auto_downsample_height_width(last_frame[key].transpose(2, 0, 1))
                pixels = rgb.reshape(3, -1).T.astype(np.float64)
                results[key] = (path, get_feature_stats(pixels, axis=0, keepdims=False))
        return results

    with temporary_attribute(encoder, "finish_episode", finish_single_frame):
        dataset.save_episode(parallel_encoding=False)


def convert_episodes_to_lerobot(
    episodes: Iterable[DatasetEpisode], output_root: str | Path, *, repo_id: str,
    fps: int, robot_type: str, features: dict, tasks: list[dict], metadata_attributes: dict,
    video_gop: int = ConversionConfig.video_gop,
    video_crf: int = ConversionConfig.video_crf,
    video_preset: int = ConversionConfig.video_preset,
) -> int:
    """Write every dataset through one native LeRobot lifecycle and metadata path."""
    build_metadata = prepare_dataset_metadata(repo_id, tasks)
    from PIL import Image
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    encoding = dict(encoder="libsvtav1", crf=video_crf, gop=video_gop, preset=video_preset,
                    pixel_format="yuv420p", lossless=False)
    with staged_directory(output_root, allow_empty=True, create_root=False) as staged:
        dataset = LeRobotDataset.create(
            repo_id=repo_id, root=staged, fps=fps, robot_type=robot_type,
            features=features, use_videos=any(value["dtype"] == "video" for value in features.values()),
            video_backend="pyav", vcodec=encoding["encoder"], streaming_encoding=True,
            encoder_threads=4, image_writer_threads=4,
            encoder_queue_maxsize=0,
        )
        records = []
        camera_keys = dataset.meta.camera_keys
        rgb_shapes = {}
        for name in VISION_CAMERAS:
            key = f"observation.images.{name}"
            if key in features:
                rgb_shapes[key] = features[key]["shape"]
        try:
            if dataset.meta.video_keys:
                encoder = dataset._streaming_encoder
                encoder.g, encoder.crf, encoder.preset = encoding["gop"], encoding["crf"], encoding["preset"]
            image_statistics = []
            for episode in episodes:
                histograms = {key: np.zeros(3 * 256, np.int64) for key in camera_keys}
                first_frame = dataset.num_frames
                frame = None
                for frame in episode.frames:
                    for key, shape in rgb_shapes.items():
                        frame[key] = resize_rgb(frame[key], shape)
                    dataset.add_frame(frame)
                    for key, histogram in histograms.items():
                        histogram += Image.fromarray(frame[key]).histogram()
                _save_episode(dataset, frame)
                frames = dataset.num_frames - first_frame
                records.append({**episode.record, "frames": frames})
                image_statistics.append(_image_statistics(histograms, frames))
        finally:
            try:
                dataset.finalize()
            finally:
                dataset.stop_image_writer()
        if camera_keys:
            _write_image_statistics(dataset, image_statistics)
            metadata_attributes = {**metadata_attributes, "image_statistics": IMAGE_STATISTICS}
        if dataset.meta.video_keys:
            metadata_attributes = {**metadata_attributes, "video_encoding": encoding}
        metadata = build_metadata(
            records, instruction_indices=dataset.meta.tasks["task_index"].to_dict(), **metadata_attributes)
        write_dataset_metadata(staged, metadata)
    return metadata["frames"]


@dataclass
class HDF5EpisodeSource:
    """Adapt one task's successful pre-action recordings to the common frame stream."""
    manifest_path: Path
    episodes: int | None = None
    camera_names: tuple[str, ...] | None = ConversionConfig.camera_names
    include_markers: bool = False
    include_deformation: bool = False
    suite: str | None = None
    task_id: int | None = None
    backend: str | None = None

    def __post_init__(self):
        validate_episode_count(self.episodes)
        self.manifest_path = Path(self.manifest_path)
        entries = read_collection_entries(self.manifest_path, suite=self.suite, task_id=self.task_id)
        if self.episodes is not None and self.episodes > len(entries):
            raise ValueError(f"Requested {self.episodes} successful episodes, but only "
                             f"{len(entries)} are available in {self.manifest_path}")
        self.entries = entries[:self.episodes]
        if not self.entries:
            raise ValueError(f"No recording episodes selected from {self.manifest_path}")
        self._recording_paths = tuple((self.manifest_path.parent / entry["file"]).resolve()
                                      for entry in self.entries)
        env_args, groups = read_recording_contracts(self._recording_paths)
        validate_frame_schemas((group["sources"][0], group["contract"]) for group in groups)
        primary, *alternates = groups
        contract = primary["contract"]
        instruction = contract["task_definition"]["language_instruction"]
        for group in alternates:
            other = group["contract"]
            if (other["suite"], other["task_id"]) != (contract["suite"], contract["task_id"]):
                raise ValueError(f"Multiple task identities in one collection: {self.manifest_path}")
            if other["task_definition"]["language_instruction"] != instruction:
                raise ValueError(f"Multiple language instructions in one collection: {self.manifest_path}")
        suite = env_args["suite"].removeprefix("tac_")
        if self.suite is not None and suite != self.suite.removeprefix("tac_"):
            raise ValueError(f"Recording suite disagrees with the conversion config in {self.manifest_path}")
        for name in ("task_id", "backend"):
            expected = getattr(self, name)
            if expected is not None and expected != env_args[name]:
                raise ValueError(f"Recording {name} disagrees with the conversion config in {self.manifest_path}")
        self.spec = ObservationActionSpec.from_env_args(env_args)
        if self.camera_names is not None:
            self.spec = replace(self.spec, camera_names=tuple(self.camera_names))
        self.task = {
            **{key: env_args[key] for key in ("suite", "task_id", "task_name", "backend")},
            "instruction": instruction,
            "recording_contract": contract,
            "alternate_recording_contracts": [group["contract"] for group in alternates],
            "recording_storage": env_args["storage"],
        }
        if alternates:
            self.task["recording_version_by_source"] = {
                path: index for index, group in enumerate(groups) for path in group["sources"]}

    def _frames(self, demo, env_args, first_frame) -> Iterator[Frame]:
        observations, commands = demo["obs"], demo["actions"]
        joints = observations["joint_pos"]
        episode_spec = ObservationActionSpec.from_env_args(env_args)
        instruction = env_args["task_definition"]["language_instruction"]
        tactile_names = TACTILE_CAMERAS if self.include_markers or self.include_deformation else ()
        marker_motion = {name: observations[f"{name}_marker_motion"] for name in tactile_names}
        names = dict.fromkeys((*self.spec.camera_names, *tactile_names))
        cameras = {name: RGBSequence(observations[name]) for name in names}
        for window, images in iter_rgb_batches(cameras, first_frame, len(commands)):
            states = np.asarray(joints[window], np.float32)
            targets = episode_spec.target_action(commands[window])
            motions = {name: dataset[window] for name, dataset in marker_motion.items()}
            for index, (state, action) in enumerate(zip(states, targets, strict=True)):
                frame = {"observation.state": state, "action": action, "task": instruction}
                for name in self.spec.camera_names:
                    frame[f"observation.images.{name}"] = images[name][index]
                for name, motion in motions.items():
                    rgb = images[name][index]
                    side = name.removeprefix("gsmini_")
                    motion_frame = motion[index]
                    if self.include_markers:
                        frame[f"observation.images.marker_{side}"] = marker_image(rgb, motion_frame)
                    if self.include_deformation:
                        frame[f"observation.images.deformation_{side}"] = deformation_image(rgb, motion_frame)
                yield frame

    def iter_episodes(self, collection_index=0) -> Iterator[DatasetEpisode]:
        for number, (entry, path) in enumerate(zip(self.entries, self._recording_paths, strict=True), start=1):
            with open_recording(path) as (demo, env_args):
                if not demo.attrs.get("success", True):
                    raise ValueError(f"Recording is marked unsuccessful: {path}")
                record = dict(collection_index=collection_index, seed=int(demo.attrs["seed"]),
                              source=str(path), manifest=str(self.manifest_path))
                first_frame = supervision_start_frame(demo, path)
                if first_frame:
                    record["source_start_frame"] = first_frame
                yield DatasetEpisode(self._frames(demo, env_args, first_frame), record)
            print(f"[CONVERT] {number}/{len(self.entries)} {entry['file']}", flush=True)


def convert_sources(sources, output_root, *, repo_id, image_storage="video",
                    video_gop=ConversionConfig.video_gop, video_crf=ConversionConfig.video_crf,
                    video_preset=ConversionConfig.video_preset) -> int:
    """A task collection is one source; multitask conversion concatenates sources."""
    first = sources[0]
    features = first.spec.features(image_storage=image_storage,
                                  include_markers=first.include_markers,
                                  include_deformation=first.include_deformation)
    tasks = [dict(source.task, contract=replace(source.spec, vision_shapes=first.spec.vision_shapes).to_dict())
             for source in sources]
    attributes = {"image_storage": image_storage}
    if first.include_markers:
        attributes["markers"] = "lossless RGB FOTS marker frames"
    if first.include_deformation:
        attributes["tactile_input"] = DEFORMATION_REPRESENTATION
    episodes = (episode for index, source in enumerate(sources)
                for episode in source.iter_episodes(index))
    return convert_episodes_to_lerobot(
        episodes, output_root, repo_id=repo_id, fps=first.spec.fps,
        robot_type=f"franka_{first.task['backend']}", features=features, tasks=tasks,
        metadata_attributes=attributes,
        video_gop=video_gop, video_crf=video_crf, video_preset=video_preset,
    )


def convert_dataset(config: ConversionConfig) -> int:
    source = HDF5EpisodeSource(
        config.collection_manifest, episodes=config.episodes, camera_names=config.camera_names,
        include_markers=config.include_markers, include_deformation=config.include_deformation,
        suite=config.suite, task_id=config.task_id, backend=config.backend,
    )
    return convert_sources(
        [source], config.dataset_root, repo_id=config.repo_id, image_storage=config.image_storage,
        video_gop=config.video_gop, video_crf=config.video_crf, video_preset=config.video_preset,
    )

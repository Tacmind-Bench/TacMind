"""Dataset conversion and policy input configuration."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path

from benchmark.catalog import ROOT


def policy_input_features(features):
    """Derive RGB camera and robot-state shapes from dataset metadata."""
    from benchmark.contracts import VISION_CAMERAS
    from lerobot.datasets.utils import dataset_to_policy_features

    keys = {"observation.state", *(f"observation.images.{name}" for name in VISION_CAMERAS)}
    return dataset_to_policy_features({key: value for key, value in features.items() if key in keys})


def validate_episode_count(episodes):
    if episodes is not None and (type(episodes) is not int or episodes <= 0):
        raise ValueError("Conversion episodes must be a positive integer or null")


@dataclass(frozen=True)
class ConversionConfig:
    collection_manifest: Path
    dataset_root: Path
    repo_id: str
    episodes: int | None = None
    camera_names: tuple[str, ...] | None = ("agentview", "wristview")
    include_markers: bool = False
    include_deformation: bool = False
    image_storage: str = "video"
    video_gop: int = 8
    video_crf: int = 30
    video_preset: int = 8
    suite: str | None = None
    task_id: int | None = None
    backend: str | None = None

    def __post_init__(self):
        validate_episode_count(self.episodes)
        if self.suite is not None and not isinstance(self.suite, str):
            raise ValueError("Conversion suite must be a string")
        if self.task_id is not None and (type(self.task_id) is not int or self.task_id < 0):
            raise ValueError("Conversion task_id must be a nonnegative integer")
        for name in ("collection_manifest", "dataset_root"):
            path = Path(getattr(self, name)).expanduser()
            object.__setattr__(self, name, ROOT / path)
        if self.camera_names is not None:
            object.__setattr__(self, "camera_names", tuple(self.camera_names))

    @classmethod
    def from_file(cls, path: str | Path) -> ConversionConfig:
        config = json.loads(Path(path).read_text())
        return cls(**config)

    def to_dict(self) -> dict:
        result = asdict(self)
        for name in ("suite", "task_id", "backend"):
            if result[name] is None:
                del result[name]
        for name in ("collection_manifest", "dataset_root"):
            path = getattr(self, name)
            result[name] = str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path)
        return result

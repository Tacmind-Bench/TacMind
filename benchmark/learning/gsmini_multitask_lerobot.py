"""Convert multiple recording collections through the common dataset writer."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from benchmark.learning.config import ConversionConfig


def load_collections(index_path):
    index_path = Path(index_path).resolve()
    document = json.loads(index_path.read_text(encoding="utf-8"))
    paths = document.get("collections") if isinstance(document, dict) else None
    if not isinstance(paths, list) or not paths or any(not isinstance(path, str) or not path.strip() for path in paths):
        raise ValueError(f"{index_path}: collections must be a nonempty list of manifest paths")
    return [(index_path.parent / path).resolve() for path in paths]


def convert(index_path, output, *, repo_id, sample=False, episodes_per_task=None,
            image_storage="image", camera_names=ConversionConfig.camera_names,
            include_markers=False, include_deformation=True,
            video_gop=ConversionConfig.video_gop, video_crf=ConversionConfig.video_crf,
            video_preset=ConversionConfig.video_preset) -> int:
    manifests = load_collections(index_path)
    episode_limit = episodes_per_task
    if sample:
        manifests = manifests[:1]
        episode_limit = 1

    from benchmark.learning.data import HDF5EpisodeSource, convert_sources

    sources = [HDF5EpisodeSource(path, episodes=episode_limit,
                                 camera_names=camera_names, include_markers=include_markers,
                                 include_deformation=include_deformation)
               for path in manifests]
    return convert_sources(sources, output, repo_id=repo_id, image_storage=image_storage,
                           video_gop=video_gop, video_crf=video_crf, video_preset=video_preset)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-index", dest="index_path", metavar="SOURCE_INDEX", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--repo-id", required=True)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--sample", action="store_true")
    selection.add_argument("--episodes-per-task", type=int, help="Number of successful episodes to take from each collection")
    parser.add_argument("--image-storage", default="image")
    parser.add_argument("--camera-names", nargs="+", default=ConversionConfig.camera_names)
    parser.add_argument("--include-markers", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--include-deformation", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--video-gop", type=int, default=ConversionConfig.video_gop)
    parser.add_argument("--video-crf", type=int, default=ConversionConfig.video_crf)
    parser.add_argument("--video-preset", type=int, default=ConversionConfig.video_preset)
    try:
        convert(**vars(parser.parse_args()))
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()

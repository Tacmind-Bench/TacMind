"""Export LeRobot v3 episodes without depending on each upstream's LeRobot version."""
import json
from bisect import bisect_right
from itertools import accumulate
import operator
from pathlib import Path

from benchmark.contracts import DEFORMATION_REPRESENTATION, DEFORMATION_VIEWS
from benchmark.io import staged_directory, write_json
from policy.config import cameras, resolve


NPY_IMAGE_STORAGE = "lossless uint8 NPY; native decoded RGB"


def native_state(state):
    """Represent the parallel gripper by measured aperture alongside the seven arm joints."""
    import numpy as np

    state = np.asarray(state)
    return np.concatenate((state[..., :7], state[..., 7:9].sum(axis=-1, keepdims=True)), axis=-1)


def export_episode_jsonl(root, destination, episodes, *, tactile_images=()):
    """Write image paths relative to the prepared root and absolute action targets."""
    import numpy as np

    root = Path(root)
    fields = (("images_1", "agentview"), ("images_2", "wristview"), *tactile_images)
    with staged_directory(destination) as staged:
        for row in episodes:
            episode = f"{row['index']:06d}"
            with np.load(root / f"episode_{episode}.npz", allow_pickle=False) as data:
                states, actions = native_state(data["state"]), data["action"]
            with (staged / f"episode_{episode}.jsonl").open("w") as stream:
                for frame in range(row["length"]):
                    record = dict(state=states[frame].tolist(), action=actions[frame].tolist(),
                                  prompt=row["prompts"][frame], is_robot=True)
                    for key, camera in fields:
                        path = Path("images") / episode / camera / f"{frame:06d}.png"
                        record[key] = dict(type="image", url=path.as_posix())
                    stream.write(json.dumps(record) + "\n")
    return destination


def _preparation_settings(cfg):
    dataset = cfg["dataset"]
    settings = dict(policy_type=cfg["policy_type"], prompt=cfg.get("prompt") or None,
                dataset=dict(root=str(resolve(dataset["root"])), repo_id=dataset["repo_id"]))
    if dataset.get("format"):
        settings["dataset"]["format"] = dataset["format"]
    if cfg["policy_type"] == "tacmind0":
        settings["tactile_input"] = DEFORMATION_REPRESENTATION
    return settings


def _check_prepared_episodes(manifest, path):
    provenance = manifest["training_provenance"]["dataset"]
    expected = [(index, row["frames"]) for index, row in enumerate(provenance["metadata"]["episodes"])]
    actual = sorted((row["index"], row["length"]) for row in manifest["episodes"])
    if not expected or actual != expected or provenance["episodes"] != list(range(len(expected))):
        raise ValueError(f"Prepared data must contain every episode and frame in {path}. "
                         "Set a new prepared_root and prepare the data again.")


def write_prepared_manifest(path, cfg, **data):
    manifest = {**_preparation_settings(cfg), **data}
    _check_prepared_episodes(manifest, path)
    write_json(path, manifest)


def load_prepared(cfg):
    """Require the exported data to match the requested training inputs."""
    path = Path(cfg["prepared_root"]) / "manifest.json"
    manifest = json.loads(path.read_text())
    if cfg["policy_type"] == "tacmind0":
        from policy.tacmind0.representation import validate
        validate(manifest, path)
    expected = _preparation_settings(cfg)
    changed = [key for key in ("policy_type", "prompt")
               if key not in manifest or manifest[key] != expected[key]]
    saved = manifest.get("dataset", {})
    changed.extend(f"dataset.{key}" for key, value in expected["dataset"].items()
                   if key not in saved or saved[key] != value)
    if changed:
        raise ValueError(f"Prepared data does not match {', '.join(changed)}: {path}. "
                         "Set a new prepared_root and prepare the data again.")
    _check_prepared_episodes(manifest, path)
    return manifest


def _samples_for_preparation(dataset, views):
    """Decode consecutive frames together using LeRobot's timestamp checks."""
    import torch

    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        dataset._ensure_hf_dataset_loaded()
        video_keys = [f"observation.images.{view}" for view in views
                      if f"observation.images.{view}" in dataset.meta.video_keys]
        pending = []

        def decode(rows):
            episode = int(rows[0]["episode_index"])
            timestamps = [row["timestamp"].item() for row in rows]
            videos = dataset._query_videos({key: timestamps for key in video_keys}, episode)
            for index, row in enumerate(rows):
                images = {key: value if len(rows) == 1 else value[index] for key, value in videos.items()}
                task = dataset.meta.tasks.iloc[int(row["task_index"])].name
                yield {**images, **row, "task": task}

        for index in range(len(dataset)):
            row = dataset.hf_dataset[index]
            if pending and (int(row["episode_index"]) != int(pending[0]["episode_index"])
                            or len(pending) == 8):
                yield from decode(pending)
                pending = []
            pending.append(row)
        if pending:
            yield from decode(pending)
    finally:
        torch.set_num_threads(previous_threads)


def prepare(cfg):
    policy_type = cfg["policy_type"]
    if policy_type == "act_tactile":
        from policy.act_tactile.data import prepare as prepare_act_tactile
        return prepare_act_tactile(cfg)
    import numpy as np
    from PIL import Image
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from benchmark.learning.provenance import training_provenance

    root = Path(cfg["dataset"]["root"])
    views = cameras(policy_type)
    image_views = views
    if policy_type == "tacmind0":
        from policy.tacmind0.representation import require_dataset

        require_dataset(root)
        image_views = (*views, *DEFORMATION_VIEWS)
    prompt = cfg.get("prompt")
    target = Path(cfg["prepared_root"])
    with staged_directory(target, allow_empty=True) as staged:
        provenance = training_provenance(root)
        dataset = LeRobotDataset(cfg["dataset"]["repo_id"], root=root, video_backend="pyav")
        records, states, actions, prompts = [], [], [], []
        current = None

        def finish():
            if current is None:
                return
            np.savez(staged / f"episode_{current:06d}.npz", state=np.stack(states), action=np.stack(actions))
            records.append(dict(index=current, length=len(states), prompts=list(prompts)))

        for sample in _samples_for_preparation(dataset, image_views):
            episode = int(sample["episode_index"])
            if episode != current:
                finish()
                current = episode
                states, actions, prompts = [], [], []
                image_root = staged / "images" / f"{episode:06d}"
                for view in image_views:
                    (image_root / view).mkdir(parents=True, exist_ok=True)
            state = np.asarray(sample["observation.state"], dtype=np.float32)
            action = np.asarray(sample["action"], dtype=np.float32)
            frame = len(states)
            for view in image_views:
                pixels = np.asarray(sample[f"observation.images.{view}"]).transpose(1, 2, 0)
                rgb = np.rint(np.clip(pixels, 0, 1) * 255).astype(np.uint8)
                Image.fromarray(np.ascontiguousarray(rgb)).save(
                    image_root / view / f"{frame:06d}.png", compress_level=1)
            states.append(state)
            actions.append(action)
            prompts.append(prompt or sample["task"])
        finish()
        write_prepared_manifest(staged / "manifest.json", cfg, cameras=views, episodes=records,
                                training_provenance=provenance)
    return target


class EpisodeDataset:
    """Raw absolute targets with clamped chunks and optional episode-zero tactile baselines."""
    BASELINE_CACHE_BYTES = 32 * 1024 * 1024

    def __init__(self, root, horizon, views, *, tactile_baselines=False):
        from collections import OrderedDict
        import numpy as np
        self.root, self.horizon, self.views = Path(root), horizon, views
        self.tactile_baselines = tactile_baselines
        self._baselines, self._baseline_bytes = OrderedDict(), 0
        self._image_arrays = OrderedDict()
        self.manifest = json.loads((self.root / "manifest.json").read_text())
        storage = self.manifest.get("image_storage")
        if storage not in (None, NPY_IMAGE_STORAGE, "native decoded uint8 RGB"):
            raise ValueError(f"Unsupported prepared image storage {storage!r} in {self.root}")
        self._packed_images = storage is not None
        self.arrays = {}
        self.offsets = list(accumulate((row["length"] for row in self.manifest["episodes"]), initial=0))
        self._action_offsets = np.arange(horizon)
        for row in self.manifest["episodes"]:
            with np.load(self.root / f"episode_{row['index']:06d}.npz", allow_pickle=False) as data:
                self.arrays[row["index"]] = {key: data[key] for key in ("state", "action")}

    def __len__(self):
        return self.offsets[-1]

    def locate(self, index):
        """Resolve a frame without storing a Python object for every dataset row."""
        index = operator.index(index)
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        episode = bisect_right(self.offsets, index) - 1
        return self.manifest["episodes"][episode], index - self.offsets[episode]

    def _read_image(self, folder, frame):
        import numpy as np
        if not self._packed_images:
            from PIL import Image
            with Image.open(folder / f"{frame:06d}.png") as image:
                return np.array(image)
        path = folder.with_suffix(".npy")
        if path not in self._image_arrays:
            if len(self._image_arrays) >= 32:
                self._image_arrays.popitem(last=False)
            self._image_arrays[path] = np.load(path, mmap_mode="r", allow_pickle=False)
        self._image_arrays.move_to_end(path)
        return np.array(self._image_arrays[path][frame])

    def _baseline(self, folder, first_frame=None):
        if folder in self._baselines:
            self._baselines.move_to_end(folder)
            return self._baselines[folder].copy()
        if first_frame is None:
            first_frame = self._read_image(folder, 0)
        if first_frame.nbytes <= self.BASELINE_CACHE_BYTES:
            while self._baseline_bytes + first_frame.nbytes > self.BASELINE_CACHE_BYTES:
                _, removed = self._baselines.popitem(last=False)
                self._baseline_bytes -= removed.nbytes
            self._baselines[folder] = first_frame.copy()
            self._baseline_bytes += first_frame.nbytes
        return first_frame.copy()

    def __getitem__(self, index):
        import numpy as np
        row, frame = self.locate(index)
        episode = row["index"]
        source = self.arrays[episode]["action"][frame:frame + self.horizon]
        if len(source) == self.horizon:
            actions = source.copy()
        else:
            actions = np.empty((self.horizon, *source.shape[1:]), dtype=source.dtype)
            actions[:len(source)] = source
            actions[len(source):] = source[-1]
        data = dict(state=self.arrays[episode]["state"][frame].copy(),
                    actions=actions,
                    is_pad=self._action_offsets >= len(source),
                    prompt=row["prompts"][frame])
        for view in self.views:
            folder = self.root / "images" / f"{episode:06d}" / view
            data[view] = self._read_image(folder, frame)
            if self.tactile_baselines and view.startswith("gsmini_"):
                data[view + ".baseline"] = self._baseline(folder, data[view] if frame == 0 else None)
        return data


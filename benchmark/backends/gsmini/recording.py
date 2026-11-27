"""Record one episode in the collector's staging directory."""

from __future__ import annotations

from pathlib import Path
from contextlib import contextmanager
from contextvars import ContextVar

from benchmark.contracts import VISION_CAMERAS, camera_image

EPISODE_COMPRESSION = "zstd"
_VISION_CRF = ContextVar("vision_crf", default=0)


@contextmanager
def vision_compression(crf):
    """Scope visual compression to this collector; tactile streams remain lossless."""
    token = _VISION_CRF.set(crf)
    try:
        yield
    finally:
        _VISION_CRF.reset(token)


class _AsyncDatasetWriter:
    """Overlap recording writes with simulation, keeping at most one queued chunk."""

    def __init__(self, handler):
        from concurrent.futures import ThreadPoolExecutor

        self._handler = handler
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="episode-writer")
        self._pending = None
        self._closed = False

    def _wait(self):
        if self._pending is not None:
            try:
                self._pending.result()
            finally:
                self._pending = None

    def append_data(self, data):
        import torch

        self._wait()
        # Transfer on the producing stream; the worker owns a stacked CPU chunk.
        streams = {}

        def to_cpu(value):
            if isinstance(value, dict):
                return {key: to_cpu(item) for key, item in value.items()}
            if value.is_cuda:
                streams[value.device] = torch.cuda.current_stream(value.device)
                return torch.empty_like(value, device="cpu", pin_memory=True).copy_(
                    value.detach(), non_blocking=True)
            return value.detach().to("cpu", non_blocking=True)

        chunk = to_cpu(data)
        # Let collection continue while the disk worker waits for these copies.
        events = []
        for stream in streams.values():
            event = torch.cuda.Event()
            event.record(stream)
            events.append(event)

        def write():
            for event in events:
                event.synchronize()
            self._handler.append_data(chunk)

        self._pending = self._executor.submit(write)

    def end_episode(self, success):
        self._wait()
        self._handler.end_episode(success=success)

    def close(self):
        if self._closed:
            return
        self._closed = True
        try:
            self._wait()
        finally:
            self._executor.shutdown(wait=True)
            self._handler.close()


def _start_episode(resources, env, output: Path, suite: str, seed: int,
                   extra_env_args: dict | None = None, *, task: dict):
    """Write to the publication context's path and finalize when resources exit."""
    from benchmark.backends.gsmini.environment import environment_contract
    from isaaclab.utils.datasets import EpisodeData
    from benchmark.backends.gsmini.episode_writer import StreamingEpisodeWriter
    from benchmark.io.image_storage import RGB_STORAGE, rgb_storage

    vision_crf = _VISION_CRF.get()

    suite_name = suite.removeprefix("tac_")
    compression_level = 3
    env_args = {
        "env_name": f"TacMind-Tac{suite_name.title()}-{task['task_id']}-GelSightMini", "type": 2,
        **environment_contract(env, task, suite=suite),
        "observations": "agentview,wristview,gsmini_left,gsmini_right,joint_pos,joint_vel",
    }
    env_args.update(extra_env_args or {})
    marker_cfg = env.scene["gsmini_left"].cfg.marker_motion_sim_cfg
    env_args["gsmini_marker_motion"] = {
        "simulator": "FOTS",
        "model_version": "fots-centroid-v2",
        "coordinate_order": "x,y pixels",
        "frame_order": "initial,current",
        "marker_grid": [marker_cfg.marker_params.num_markers_row,
                        marker_cfg.marker_params.num_markers_col],
        "units": "pixels",
    }
    if marker_cfg.motion_source == "target_pose":
        env_args["gsmini_marker_motion"].update({
            "model_version": "fots-relative-pose-v2",
            "motion_source": "contact-local tool pose relative to image-aligned gel camera",
            "pixels_per_mm": marker_cfg.mm_to_pixel,
            "contact_gate": "Taxim indentation and deformed-gel contact mask",
            "normal_reference": "positive displacement from Taxim's unloaded curved gel",
            "calibration": "FOTS approximate deformation; no hardware shear/force calibration",
            "rgb": "raw Taxim unchanged; marker coordinates are a separate observation",
        })
    env_args["gsmini_contact"] = {
        "units": "N", "frame": "world", "components": "normal XYZ and tangent XYZ",
        "tangent_field": "obs/gsmini_gel_target_tangent_force_w",
        "tangent_source": "native gel surface-contact friction forces; configured target filters",
        "tangent_sampling": "current pre-action control boundary; no tangent history",
        "side_order": ["left", "right"],
        "filter_paths": list(env.scene["gsmini_left_contact"].cfg.filter_prim_paths_expr),
        "history_length": env.cfg.decimation, "physics_dt": env.cfg.sim.dt,
        "history_order": "oldest to newest",
        "time_reference": "environment control clock; pre-action",
        "required_for_grasp": False,
    }
    env_args["storage"] = {"compression": EPISODE_COMPRESSION, "compression_level": compression_level,
                           "lossless": vision_crf == 0,
                           "vision": rgb_storage(vision_crf),
                           "tactile_rgb": dict(RGB_STORAGE)}
    handler = StreamingEpisodeWriter(output, env_args=env_args, seed=seed,
                                     vision_crf=vision_crf, compression_level=compression_level)
    env.handler = _AsyncDatasetWriter(handler)
    env.episode = EpisodeData()
    resources.push(lambda exc_type, exc, traceback: _end_episode(env, exc_type is None))


def _prepare_recording_step(env, action):
    """Buffer one pre-action frame and stream each complete 64-frame chunk."""
    episode = env.episode
    if episode is None:
        return
    robot = env.scene["robot"]
    # EpisodeData clones samples; the async writer transfers each chunk on flush.
    episode.add("actions", action[0].detach())
    episode.add("obs/joint_pos", robot.data.joint_pos[0].detach())
    episode.add("obs/joint_vel", robot.data.joint_vel[0].detach())
    for name in VISION_CAMERAS:
        episode.add(f"obs/{name}", camera_image(env, name))
    for side in ("left", "right"):
        sensor = f"gsmini_{side}"
        episode.add(f"obs/{sensor}", camera_image(env, sensor))
        episode.add(f"obs/{sensor}_marker_motion", env.scene[sensor].data.output["marker_motion"][0].detach())
    if env.record_task_observations is not None:
        env.record_task_observations(episode)
    _record_contact_observations(env, episode)
    if len(episode.data["actions"]) >= 64:
        _flush_episode(env)


def _record_contact_observations(env, episode):
    """Keep native physical-step histories, without summing candidate filters."""
    import torch

    samples = {}
    for part, sensor in (("gel", "contact"), ("case", "case_contact")):
        sensors = [env.scene[f"gsmini_{side}_{sensor}"].data for side in ("left", "right")]
        for name, field in (("target_normal_force_w", "force_matrix_w"), ("net_normal_force_w", "net_forces_w")):
            key = f"obs/gsmini_{part}_{name}"
            samples[key] = torch.stack([getattr(data, field)[0].sum(dim=0) for data in sensors])
            history = [getattr(data, field + "_history")[0].sum(dim=1) for data in sensors]
            samples[key + "_history"] = torch.stack(history, dim=1).flip(0)
    surfaces = [env.scene[f"gsmini_{side}_surface_contact"].data for side in ("left", "right")]
    samples["obs/gsmini_gel_target_tangent_force_w"] = torch.stack(
        [data.friction_forces_w[0].sum(dim=0) for data in surfaces])
    for name, value in samples.items():
        episode.add(name, value.detach())
    length = samples["obs/gsmini_case_net_normal_force_w_history"].shape[0]
    times = (torch.arange(1 - length, 1, dtype=torch.float64)
             * env.cfg.sim.dt + env.common_step_counter * env.step_dt)
    episode.add("obs/gsmini_contact_time", times)


def _flush_episode(env):
    """Bound image-buffer memory while keeping one continuous demonstration."""
    episode = env.episode
    if episode.is_empty():
        return
    episode.pre_export()
    env.handler.append_data(episode.data)
    episode.data = {}


def _end_episode(env, success):
    """Keep the final buffered frames on both successful and failed attempts."""
    try:
        _flush_episode(env)
        env.handler.end_episode(success=success)
    finally:
        env.handler.close()

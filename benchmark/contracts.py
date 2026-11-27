"""Shared pre-action observations and absolute joint targets for the Panda RGB profile."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
import math
from typing import TYPE_CHECKING

from benchmark.scene.cameras import CAMERAS

if TYPE_CHECKING:
    import numpy as np

ACTION_REPRESENTATION = "absolute target joint positions; continuous gripper"
GRIPPER_REPRESENTATION = "continuous [-1, 1]; -1 closed, +1 open"
VISION_CAMERAS = tuple(CAMERAS)
TACTILE_CAMERAS = ("gsmini_left", "gsmini_right")
DEFORMATION_VIEWS = ("deformation_left", "deformation_right")
DEFORMATION_REPRESENTATION = "fots-deformation-arrows-v1"
RECORDING_FORMAT = "tacmind.recording.v2"
COLLECTION_FORMAT = "tacmind.collection.v2"
DATASET_FORMAT = "tacmind.lerobot.v2"
COMMAND_REPRESENTATION = "affine controller commands; continuous gripper"
ARM_JOINT_NAMES = tuple(f"panda_joint{i}" for i in range(1, 8))
FINGER_JOINT_NAMES = ("panda_finger_joint1", "panda_finger_joint2")
STATE_NAMES = (*ARM_JOINT_NAMES, *FINGER_JOINT_NAMES)


def camera_image(env, name: str):
    """Read the same raw pre-action RGB sample for recording."""
    observations = env.obs_buf
    if name in observations["vision"]:
        return observations["vision"][name][0].detach()
    return observations["tactile"][name.rsplit("_", 1)[-1]][0].detach()


def resize_rgb(pixels, shape):
    """Map an HWC uint8 camera frame to the requested image grid."""
    if pixels.shape[:2] == tuple(shape[:2]):
        return pixels
    import numpy as np
    from PIL import Image

    height, width = shape[:2]
    return np.array(Image.fromarray(pixels).resize((width, height), Image.Resampling.BILINEAR))


def joint_action_metadata(env) -> dict:
    """Read the resolved native controller mapping without changing its settings."""
    import torch

    robot, arm = env.scene["robot"], env.action_manager.get_term("arm_action")
    ids, names = robot.find_joints(arm.cfg.joint_names, preserve_order=arm.cfg.preserve_order)
    mapping = {}
    for name, value in (("arm_offset", arm._offset), ("arm_scale", arm._scale)):
        value = torch.as_tensor(value).reshape(-1)
        value = value.expand(arm.action_dim) if value.numel() == 1 else value.reshape(-1, arm.action_dim)[0]
        mapping[name] = value.detach().cpu().tolist()
    return {"state_names": list(robot.joint_names), "arm_joint_names": list(names),
            "arm_position_limits": robot.data.joint_pos_limits[0, ids].detach().cpu().tolist(),
            **mapping,
            "representation": COMMAND_REPRESENTATION,
            "gripper": GRIPPER_REPRESENTATION, "observations": "pre-action"}


def gripper_action_metadata(env) -> dict:
    """Record actual finger order and endpoints, including task-specific closed targets."""
    import torch

    gripper = env.action_manager.get_term("gripper_action")
    names = gripper._joint_names
    return {"representation": GRIPPER_REPRESENTATION, "joint_names": list(names),
            **{key: torch.as_tensor(value).reshape(-1, len(names))[0].detach().cpu().tolist()
               for key, value in (("open", gripper._open_command), ("closed", gripper._close_command))}}


def recording_contract(env_args: dict) -> dict:
    """Carry the recorded control, camera and task metadata through conversion."""
    keys = ("format", "suite", "task_id", "task_name", "control_dt", "physics_dt", "cameras",
            "joint_action", "gripper_action", "task_definition")
    if "conveyor_reset" in env_args:
        keys += ("conveyor_reset",)
    return {key: deepcopy(env_args[key]) for key in keys}


def configure_recorded_environment(cfg, recorded_contract):
    """Apply one recording's execution settings before constructing its runtime."""
    physics_dt, control_dt = recorded_contract["physics_dt"], recorded_contract["control_dt"]
    if not all(math.isfinite(dt) and dt > 0 for dt in (physics_dt, control_dt)):
        raise ValueError("Recorded physics and control periods must be finite and positive")
    decimation = round(control_dt / physics_dt)
    if decimation < 1 or not math.isclose(control_dt, decimation * physics_dt):
        raise ValueError(f"Recorded control period {control_dt} is not a whole number of physics steps of {physics_dt}")
    cfg.sim.dt = physics_dt
    cfg.decimation = cfg.sim.render_interval = decimation
    for name, values in recorded_contract["cameras"].items():
        camera = getattr(cfg.scene, name)
        camera.width, camera.height = values["resolution"]
        camera.offset.pos = tuple(values["position"])
        camera.offset.rot = tuple(values["rotation"])
        camera.offset.convention = values["convention"]
        camera.spawn.focal_length = values["focal_length"]
        camera.spawn.horizontal_aperture = values["horizontal_aperture"]
        camera.spawn.clipping_range = tuple(values["clipping_range"])
    joint = recorded_contract["joint_action"]
    arm = cfg.actions.arm_action
    arm.joint_names = list(joint["arm_joint_names"])
    arm.preserve_order = True
    arm.scale = dict(zip(arm.joint_names, joint["arm_scale"]))
    arm.offset = dict(zip(arm.joint_names, joint["arm_offset"]))
    arm.use_default_offset = False
    fingers = recorded_contract["gripper_action"]
    gripper = cfg.actions.gripper_action
    gripper.joint_names = list(fingers["joint_names"])
    gripper.open_command_expr = dict(zip(gripper.joint_names, fingers["open"]))
    gripper.close_command_expr = dict(zip(gripper.joint_names, fingers["closed"]))


@dataclass(frozen=True, kw_only=True)
class ObservationActionSpec:
    format: str = RECORDING_FORMAT
    action_representation: str = ACTION_REPRESENTATION
    camera_names: tuple[str, ...] = (*VISION_CAMERAS, *TACTILE_CAMERAS)
    state_names: tuple[str, ...] = STATE_NAMES
    arm_joint_names: tuple[str, ...] = ARM_JOINT_NAMES
    arm_offset: tuple[float, ...]
    arm_scale: tuple[float, ...]
    image_shape: tuple[int, ...] = (240, 320, 3)
    vision_shapes: tuple[tuple[int, ...], ...] = tuple(
        (*reversed(CAMERAS[name]["resolution"]), 3) for name in VISION_CAMERAS)
    fps: int
    action_space: str = "joint"
    state_space: str = "matching_action"

    @classmethod
    def from_dict(cls, value: dict) -> ObservationActionSpec:
        value = dict(value)
        if "vision_shape" in value:
            shared_shape = value.pop("vision_shape")
            if not value.get("vision_shapes"):
                value["vision_shapes"] = [shared_shape] * len(VISION_CAMERAS)
            if value.pop("tactile_keys", ()):
                raise ValueError("This checkpoint requires legacy tactile tensor inputs")
            value.pop("tactile_shape", None)
            if (value.get("action_space", "joint") != "joint"
                    or value.get("state_space", "matching_action") != "matching_action"):
                raise ValueError("Legacy checkpoint rollout requires joint actions and matching joint states")
        for name in ("camera_names", "state_names", "arm_joint_names", "arm_offset", "arm_scale", "image_shape"):
            value[name] = tuple(value[name])
        value["vision_shapes"] = tuple(tuple(shape) for shape in value["vision_shapes"])
        return cls(**value)

    @classmethod
    def from_env_args(cls, env_args: dict) -> ObservationActionSpec:
        """Read the controller/timing contract from already loaded recording metadata."""
        action = env_args["joint_action"]
        joint_fields = ("state_names", "arm_joint_names", "arm_offset", "arm_scale")
        resolutions = (env_args["cameras"][name]["resolution"] for name in VISION_CAMERAS)
        return cls(
            **{key: tuple(action[key]) for key in joint_fields},
            fps=round(1 / env_args["control_dt"]),
            vision_shapes=tuple((height, width, 3) for width, height in resolutions),
        )

    def to_dict(self) -> dict:
        return asdict(self)

    def features(self, *, image_storage="video", include_markers=False, include_deformation=False) -> dict:
        features = {
            "observation.state": {"dtype": "float32", "shape": (len(self.state_names),),
                                  "names": list(self.state_names)},
            "action": {"dtype": "float32", "shape": (len(self.arm_joint_names) + 1,),
                       "names": [f"target_{name}" for name in self.arm_joint_names]
                                + ["continuous_gripper_command"]},
        }
        for camera in self.camera_names:
            features[f"observation.images.{camera}"] = {
                "dtype": image_storage, "shape": self.camera_shape(camera),
                "names": ["height", "width", "channels"],
            }
        for view, enabled in (("marker", include_markers), ("deformation", include_deformation)):
            if enabled:
                for side in ("left", "right"):
                    features[f"observation.images.{view}_{side}"] = {
                        "dtype": "image", "shape": self.camera_shape(f"gsmini_{side}"),
                        "names": ["height", "width", "channels"],
                    }
        return features

    def camera_shape(self, camera: str) -> tuple[int, ...]:
        shapes = dict(zip(VISION_CAMERAS, self.vision_shapes))
        shapes.update(gsmini_left=self.image_shape, gsmini_right=self.image_shape)
        return shapes[camera]

    def read_joint_trajectory(self, episode) -> tuple[np.ndarray, np.ndarray]:
        """Read physical action targets and their pre-action arm positions in controller order."""
        targets = self.target_action(episode["actions"][:])
        columns = [self.state_names.index(name) for name in self.arm_joint_names]
        measured = episode["obs/joint_pos"][:][:, columns]
        if not len(targets) or targets[:, :-1].shape != measured.shape:
            raise ValueError("Expected one pre-action joint state per recorded action")
        return targets, measured

    def target_action(self, command) -> np.ndarray:
        """Convert recorded controller commands to physical joint targets."""
        import numpy as np

        command = np.asarray(command, np.float32)
        target = command[..., :len(self.arm_joint_names)] * np.asarray(self.arm_scale, np.float32) + np.asarray(self.arm_offset, np.float32)
        return np.concatenate((target, command[..., -1:]), axis=-1)

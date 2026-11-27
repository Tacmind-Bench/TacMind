"""Opt-in evaluation looks migrated from TacBenchHub; no simulator imports at load time.

The preset catalog, CLI expansion and orbit math follow
TacBenchHub/tacbenchhub/evaluation/perturbations.py. Runtime adapters in learning
use TacMind's own task/reset, lighting and recording contracts.
"""

from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass
import math
from typing import Any, TYPE_CHECKING

from benchmark.scene.collision_geometry import bounds_corners

if TYPE_CHECKING:
    import numpy as np

PERTURBATION_KINDS = ("lighting", "camera", "scale")
CAMERA_LOOKS = {
    "left": (45.0, 0.0, 1.0),
    "right": (-45.0, 0.0, 1.0),
    "high": (0.0, 10.0, 1.0),
    "low": (0.0, -10.0, 1.0),
    "far_110": (0.0, 0.0, 1.10),
    "far_120": (0.0, 0.0, 1.20),
}
MIN_EYE_HEIGHT_ABOVE_LOOK_AT_M = 0.08
SWEEP_OBJECT_SCALES = (0.85, 0.90)
WORKSPACE_HALF_XY_M = 0.45
WORKSPACE_HEIGHT_M = 0.70
FAR_CLIP_MARGIN = 1.2
MAX_ORBIT_RADIUS_SCALE = 2.5
# Flat support faces of the living_room_table collision mesh, in asset coordinates.
# The raised rim is higher and is included in the mesh bounding box.
LIVING_ROOM_TABLE_SUPPORT_Z_M = 0.283281


@dataclass(frozen=True)
class LightingLook:
    """RGB tint and intensity for the fixed direct-light and environment-fill presets."""

    name: str
    color: tuple[float, float, float]
    intensity_scale: float
    dome_color: tuple[float, float, float]
    dome_intensity_scale: float
    exposure_ev: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name, "color": list(self.color), "dome_color": list(self.dome_color),
            "intensity_scale": self.intensity_scale,
            "dome_intensity_scale": self.dome_intensity_scale, "exposure_ev": self.exposure_ev,
        }


LIGHTING_LOOKS = {
    "warm": LightingLook("warm", (1.0, 0.48, 0.16), 1.25, (1.0, 0.52, 0.18), 0.55),
    "cool": LightingLook("cool", (0.48, 0.68, 1.0), 1.20, (0.42, 0.64, 1.0), 0.95),
    "fluorescent": LightingLook("fluorescent", (0.72, 1.0, 0.62), 1.05, (0.78, 1.0, 0.68), 0.85),
    "night": LightingLook("night", (1.0, 0.96, 0.90), 0.035, (0.96, 0.94, 0.90), 0.012, 1.5),
}


@dataclass(frozen=True)
class AgentviewOrbitResult:
    """Resolved agentview extrinsics after an orbit around the look-at point."""

    position: tuple[float, float, float]
    rotation_wxyz: tuple[float, float, float, float]
    look_at: tuple[float, float, float]
    yaw_rad: float
    clipping_range: tuple[float, float]
    radius_scale: float
    pitch_rad: float = 0.0
    distance_scale: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "position": list(self.position),
            "rotation_wxyz": list(self.rotation_wxyz),
            "look_at": list(self.look_at),
            "yaw_deg": math.degrees(self.yaw_rad),
            "pitch_deg": math.degrees(self.pitch_rad),
            "clipping_range": list(self.clipping_range),
            "radius_scale": self.radius_scale,
            "distance_scale": self.distance_scale,
        }


@dataclass(frozen=True)
class EvalPerturbationSpec:
    """Select recorded nominal conditions or the fixed evaluation presets."""

    lighting_preset: str | None = None
    camera_preset: str | None = None
    object_scale: float = 1.0

    @property
    def lighting(self):
        return self.lighting_preset is not None

    @property
    def camera(self):
        return self.camera_preset is not None

    @property
    def scale(self):
        return self.object_scale != 1.0

    @property
    def enabled(self):
        return self.lighting or self.camera or self.scale

    @property
    def kinds(self):
        return tuple(kind for kind in PERTURBATION_KINDS if getattr(self, kind))

    @property
    def signed_camera_yaw_rad(self):
        return math.radians(CAMERA_LOOKS[self.camera_preset][0])

    @property
    def signed_camera_pitch_rad(self):
        return math.radians(CAMERA_LOOKS[self.camera_preset][1])

    @property
    def camera_distance_scale(self):
        return CAMERA_LOOKS[self.camera_preset][2]

    def lighting_look(self):
        return LIGHTING_LOOKS[self.lighting_preset]

    def to_dict(self):
        yaw, pitch, distance = CAMERA_LOOKS[self.camera_preset] if self.camera else (0.0, 0.0, 1.0)
        return {
            "enabled": self.enabled, "kinds": list(self.kinds),
            "lighting_preset": self.lighting_preset,
            "lighting": self.lighting_look().to_dict() if self.lighting else None,
            "camera_preset": self.camera_preset,
            "camera_side": self.camera_preset if yaw else None,
            "camera_yaw_deg": abs(yaw) if yaw else None,
            "camera_pitch_deg": abs(pitch) if pitch else None,
            "camera_radius_scale": distance if distance != 1.0 else None,
            "object_scale": self.object_scale,
        }


def catalog_robustness_looks():
    """The twelve independent lighting, camera and scale conditions."""
    return (
        *((f"lighting_{name}", EvalPerturbationSpec(lighting_preset=name)) for name in LIGHTING_LOOKS),
        *((f"camera_{name}", EvalPerturbationSpec(camera_preset=name)) for name in CAMERA_LOOKS),
        *((f"scale_{round(scale * 100):03d}", EvalPerturbationSpec(object_scale=scale))
          for scale in SWEEP_OBJECT_SCALES),
    )


def expand_eval_perturbations(kinds: Sequence[str] | None):
    """Omitted kinds select nominal conditions; an empty list selects all presets."""
    if kinds is None:
        return (("identity", EvalPerturbationSpec()),)
    selected = set(kinds or PERTURBATION_KINDS)
    return tuple((name, spec) for name, spec in catalog_robustness_looks()
                 if selected.intersection(spec.kinds))


def horizontal_fov_rad(focal_length: float, horizontal_aperture: float) -> float:
    return 2.0 * math.atan(horizontal_aperture / (2.0 * focal_length))


def orbit_agentview(
    position: Sequence[float],
    rotation_wxyz: Sequence[float],
    *,
    yaw_rad: float,
    pitch_rad: float,
    distance_scale: float,
    look_at_z: float,
    horizontal_fov_rad: float,
    clipping_range: Sequence[float],
    pull_back: bool,
) -> AgentviewOrbitResult:
    """Orbit the OpenGL agentview about the workspace look-at.

    Yaw is a left/right orbit in the XY plane. Pitch raises or lowers the eye
    around the camera's right axis. Distance scales radius along the look
    vector. Desktop yaw orbits may pull back so the table stays in frame;
    pitch and dolly do not.
    """
    import numpy as np

    eye = np.array(position, dtype=float)
    near_clip, far_clip = (float(clipping_range[0]), float(clipping_range[1]))
    look_at = _look_at_on_plane(eye, rotation_wxyz, look_at_z)
    yaw = float(yaw_rad)
    pitch = float(pitch_rad)
    distance = float(distance_scale)
    orbited_eye = eye
    if abs(yaw) >= 1.0e-12:
        orbited_eye = _rotate_around_z(orbited_eye, look_at, yaw)
    if abs(pitch) >= 1.0e-12:
        orbited_eye = _pitch_around_look_at(orbited_eye, look_at, pitch)
    if abs(distance - 1.0) >= 1.0e-12:
        orbited_eye = look_at + (orbited_eye - look_at) * distance
    min_z = look_at[2] + MIN_EYE_HEIGHT_ABOVE_LOOK_AT_M
    if orbited_eye[2] < min_z:
        orbited_eye[2] = min_z
    if pull_back and abs(yaw) >= 1.0e-12:
        pulled_eye, radius_scale = _pull_back_to_frame(
            orbited_eye,
            look_at,
            horizontal_fov_rad=float(horizontal_fov_rad),
            near_clip=near_clip,
            far_clip=far_clip,
            workspace_half_xy=WORKSPACE_HALF_XY_M,
            workspace_height=WORKSPACE_HEIGHT_M,
        )
        new_far = max(
            far_clip,
            FAR_CLIP_MARGIN
            * _max_corner_distance(
                pulled_eye,
                look_at,
                workspace_half_xy=WORKSPACE_HALF_XY_M,
                workspace_height=WORKSPACE_HEIGHT_M,
            ),
        )
    else:
        pulled_eye, radius_scale = orbited_eye, 1.0
        new_far = far_clip
    new_rotation = _look_at_opengl_wxyz(pulled_eye, look_at)
    return AgentviewOrbitResult(
        position=tuple(pulled_eye.tolist()),
        rotation_wxyz=tuple(new_rotation.tolist()),
        look_at=tuple(look_at.tolist()),
        yaw_rad=yaw,
        clipping_range=(near_clip, float(new_far)),
        radius_scale=radius_scale,
        pitch_rad=pitch,
        distance_scale=distance,
    )


def _look_at_on_plane(
    eye: np.ndarray,
    rotation_wxyz: Sequence[float],
    plane_z: float,
) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    forward = Rotation.from_quat(rotation_wxyz, scalar_first=True).apply((0.0, 0.0, -1.0))
    t = (float(plane_z) - eye[2]) / forward[2]
    return eye + forward * t


def _rotate_around_z(
    eye: np.ndarray,
    look_at: np.ndarray,
    yaw_rad: float,
) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    return look_at + Rotation.from_euler("z", yaw_rad).apply(eye - look_at)


def _pitch_around_look_at(
    eye: np.ndarray,
    look_at: np.ndarray,
    pitch_rad: float,
) -> np.ndarray:
    """Rotate the eye around the look-at. Positive pitch raises the camera."""
    import numpy as np
    from scipy.spatial.transform import Rotation

    rel = eye - look_at
    axis = np.cross(rel, (0.0, 0.0, 1.0))
    axis /= np.linalg.norm(axis)
    return look_at + Rotation.from_rotvec(axis * pitch_rad).apply(rel)


def _workspace_corners(
    look_at: np.ndarray,
    *,
    workspace_half_xy: float,
    workspace_height: float,
) -> np.ndarray:
    import numpy as np

    lower = (look_at[0] - workspace_half_xy, look_at[1] - workspace_half_xy, look_at[2])
    upper = (look_at[0] + workspace_half_xy, look_at[1] + workspace_half_xy,
             look_at[2] + workspace_height)
    return np.array(bounds_corners((lower, upper)))


def _max_corner_distance(
    eye: np.ndarray,
    look_at: np.ndarray,
    *,
    workspace_half_xy: float,
    workspace_height: float,
) -> float:
    import numpy as np

    corners = _workspace_corners(look_at, workspace_half_xy=workspace_half_xy,
                                workspace_height=workspace_height)
    return float(np.linalg.norm(corners - eye, axis=1).max())


def _look_at_opengl_wxyz(
    eye: np.ndarray,
    target: np.ndarray,
) -> np.ndarray:
    import numpy as np
    from scipy.spatial.transform import Rotation

    cam_z = eye - target
    cam_z /= np.linalg.norm(cam_z)
    cam_x = np.cross((0.0, 0.0, 1.0), cam_z)
    cam_x /= np.linalg.norm(cam_x)
    cam_y = np.cross(cam_z, cam_x)
    return Rotation.from_matrix(np.column_stack((cam_x, cam_y, cam_z))).as_quat(scalar_first=True)


def _pull_back_to_frame(
    eye: np.ndarray,
    look_at: np.ndarray,
    *,
    horizontal_fov_rad: float,
    near_clip: float,
    far_clip: float,
    workspace_half_xy: float,
    workspace_height: float,
) -> tuple[np.ndarray, float]:
    import numpy as np
    from scipy.spatial.transform import Rotation

    offset = eye - look_at
    corners = _workspace_corners(
        look_at,
        workspace_half_xy=workspace_half_xy,
        workspace_height=workspace_height,
    )
    best_eye = eye
    best_scale = 1.0
    scale = 1.0
    half_fov_tangent = math.tan(0.5 * horizontal_fov_rad)
    while scale <= MAX_ORBIT_RADIUS_SCALE + 1.0e-9:
        candidate = look_at + offset * scale
        rotation = _look_at_opengl_wxyz(candidate, look_at)
        relative = corners - candidate
        local = Rotation.from_quat(rotation, scalar_first=True).apply(relative, inverse=True)
        far = np.maximum(far_clip, FAR_CLIP_MARGIN * np.linalg.norm(relative, axis=1))
        half_width = np.abs(local[:, 2]) * half_fov_tangent
        inside = ((local[:, 2] < -near_clip) & (local[:, 2] > -far)
                  & (np.abs(local[:, 0]) <= half_width) & (np.abs(local[:, 1]) <= half_width))
        if inside.all():
            return candidate, scale
        best_eye = candidate
        best_scale = scale
        scale += 0.05
    return best_eye, best_scale


def perturb_task(task, suite, look):
    """Copy task geometry; retain authored robot, materials, mass and timing."""
    result = deepcopy(task)
    if not look.scale:
        return result
    factor = look.object_scale
    result['_eval_object_scale'] = factor
    if suite == 'tac_dynamic':
        episode = result['episode_config']
        for key in ('payload_scale', 'fixture_scale', 'source_holder_scale'):
            if key in episode:
                episode[key] *= factor
        # These are world-metre offsets, not asset-local grasp coordinates.
        scalar = ('success_radial_tolerance_m', 'fixture_mount_clearance_m', 'base_mount_clearance_m',
                  'target_fixture_opening_x_m', 'target_fixture_opening_y_m',
                  'target_fixture_wall_height_m')
        vectors = ('goal_offset_in_fixture_m', 'target_entry_local_m',
                   'bore_entry_offset_in_fixture_m', 'source_payload_offset_m',
                   'success_axial_range_m')
        for key in scalar:
            if key in episode:
                episode[key] *= factor
        for key in vectors:
            if key in episode:
                episode[key] = [v * factor for v in episode[key]]
    else:
        result['_eval_nominal_task'] = deepcopy(task)
        for spec in result['objects'].values():
            spec['scale'] = [v * factor for v in spec['scale']]
        # ref_local_offset and in-hand grasp points are already multiplied by
        # object.scale in TacMind. Scaling those here would apply the factor twice.
        for goal in result['goals']:
            for key in ('xy_threshold', 'height_threshold', 'height_diff', 'min_retrieval_distance_m'):
                if key in goal:
                    goal[key] *= factor
            for key in ('target_local_offset', 'insertion_entry_local', 'distance_range',
                        'height_range', 'vertical_separation_range', 'thread_engagement_range'):
                if key in goal:
                    goal[key] = [v * factor for v in goal[key]]
    return result


def perturb_reset_poses(task, poses, factor):
    """Scale local seating offsets after the nominal seeded sampler.

    World XY randomization and quaternions are preserved. Assemblies shrink
    about their own support roots, independent objects about the table plane.
    This also covers hard-coded precision reset geometry without duplicating it.
    """
    result = deepcopy(poses)
    table = task['fixtures']['living_room_table']
    surface = table['initial_pose'][2] + table['scale'][2] * LIVING_ROOM_TABLE_SUPPORT_Z_M
    for pose in result.values():
        xyz = pose['position']
        xyz[2] = surface + (xyz[2] - surface) * factor

    def scale_xy(names, anchor):
        for name in names:
            xyz = result[name]['position']
            xyz[:2] = [anchor[i] + (poses[name]['position'][i] - anchor[i]) * factor
                       for i in (0, 1)]

    for group in task.get('randomization_groups', {}).values():
        members = group['members']
        first = next(iter(members))
        anchor = [poses[first]['position'][i] - members[first][i] for i in (0, 1)]
        scale_xy(members, anchor)
    contract = task.get('reset_contract') or {}
    mode = contract.get('mode')
    anchor_name = None
    if mode in ('box_bottom', 'object_search'):
        anchor_name = contract['box']
        names = [contract['object']]
    elif mode == 'ball_sorting':
        anchor_name = contract['base']
        names = [contract[key] for key in ('golf', 'table_tennis', 'blank')]
    elif mode == 'blind_permutation':
        anchor_name = contract['station']
        names = [role['object'] for role in contract['roles'].values()]
    elif mode == 'exchange_layout':
        names = [name for group in contract['exchange_groups'] for name in group]
        # The station/deck/parts box is part of TacMind's scaled collision
        # assembly, so slot centres and token seating heights shrink together.
        anchor_name = contract['scale_anchor']
    if anchor_name is not None:
        scale_xy(names, poses[anchor_name]['position'])
    return result

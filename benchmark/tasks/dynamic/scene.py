"""TacDynamic scene construction and physics configuration."""

from __future__ import annotations


import math
import random
from contextlib import contextmanager
from copy import deepcopy

from benchmark.backends.gsmini.geometry import _set_housing_rest_offsets, asset_bounds_cache


PLATFORM_PATH = "/World/BeltTaskPlatform"
MOVING_ASSET_PATH = "/World/PreviewMovingAsset"
MOVING_SOURCE_HOLDER_PATH = "/World/PreviewSourceHolder"
PLATFORM_FIXTURE_JOINT_PATH = "/World/TacDynamicPlatformFixtureJoint"
PLATFORM_SOURCE_HOLDER_JOINT_PATH = "/World/TacDynamicPlatformSourceHolderJoint"
PLATFORM_MOUNTS = {
    "bolted_fixture": ("fixture", PLATFORM_FIXTURE_JOINT_PATH),
    "bolted_source_holder": ("source_holder", PLATFORM_SOURCE_HOLDER_JOINT_PATH),
}
# The existing platform is a solid metallic cuboid, modeled at aluminum density.
PLATFORM_DENSITY_KG_M3 = 2700.0
GSMINI_PAD_FRICTION = 0.5


def configure_gsmini_pad_material(stage, robot_path: str) -> None:
    """Give the physical gel pads a dissipative rubber contact in this scene only."""
    from pxr import Usd

    material = stage.GetPrimAtPath(f"{robot_path}/PhysicsMaterial")
    if not material:
        raise ValueError(f"Missing GSmini pad material: {robot_path}/PhysicsMaterial")
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        for name, value in (("physics:staticFriction", GSMINI_PAD_FRICTION),
                            ("physics:dynamicFriction", GSMINI_PAD_FRICTION),
                            ("physics:restitution", 0.0)):
            attribute = material.GetAttribute(name)
            if not attribute:
                raise ValueError(f"Missing GSmini pad material property: {name}")
            attribute.Set(value)
    print(f"[PHYSICS] GSmini pad friction={GSMINI_PAD_FRICTION:.1f}, restitution=0", flush=True)


def dynamic_goal_quaternion(task: dict) -> tuple[float, float, float, float]:
    """Return the task's final authored object orientation in its fixture frame."""
    return tuple(task["episode_config"]["expected_object_local_quat_wxyz"])


def moving_asset_role(task: dict) -> str:
    """Return the asset carried by the conveyor for this transfer direction."""
    profile = task["episode_config"]["profile"]
    if profile == "table_to_platform":
        return "fixture"
    if profile == "platform_to_table":
        return "object"
    raise ValueError(f"Unknown TacDynamic profile {profile!r}")


def dynamic_scene_roles(task: dict) -> dict[str, str | None]:
    """Map task assets to moving and tabletop roles from the task profile."""
    episode = task["episode_config"]
    moving = moving_asset_role(task)
    if moving == "object":
        return {"moving": moving, "tabletop": None, "static_fixture": "fixture",
                "source_holder": episode["source_holder_type"]}
    in_hand = bool(episode["in_hand_reset"])
    return {"moving": moving, "tabletop": None if in_hand else "object", "static_fixture": None,
            "source_holder": None if in_hand else episode["source_holder_type"]}


def dynamic_asset_scale(task: dict, role: str) -> tuple[float, float, float]:
    """Return the authored family scale, including its task-specific geometry rule."""
    episode = task["episode_config"]
    scale = float(episode[{"object": "payload_scale", "fixture": "fixture_scale"}[role]])
    if episode["object_family"] == "key":
        scale *= 1.5
    return (scale,) * 3


def asset_minimum_z(asset_stage) -> float:
    """Read the authored lower bound used to place an asset on a support."""
    bbox = asset_bounds_cache().ComputeWorldBound(asset_stage.GetDefaultPrim())
    return bbox.ComputeAlignedRange().GetMin()[2]


def dynamic_payload_task(task: dict) -> dict:
    """Share the authored payload and in-hand reset contract across collection and evaluation."""
    episode = task["episode_config"]
    in_hand = bool(episode["in_hand_reset"])
    reset = deepcopy(episode["in_hand_reset"])
    if in_hand:
        reset["grasp_point_local"] = episode["in_hand_grasp_local_m"]
        reset["in_hand_object_local_quat_wxyz"] = episode["in_hand_object_local_quat_wxyz"]
    return {
        "obj_of_interest": ["object"],
        "objects": {"object": {
            "type": episode["payload_asset_type"],
            "scale": dynamic_asset_scale(task, "object"),
        }},
        "goals": [{
            "target": "fixture",
            "target_local_offset": episode["goal_offset_in_fixture_m"],
            "expected_object_local_quat": dynamic_goal_quaternion(task),
            "xy_threshold": episode["success_radial_tolerance_m"],
        }],
        "reset_contract": reset,
    }


def dynamic_source_payload_position(task: dict, holder_position) -> tuple[float, ...]:
    """Place a source payload at its authored offset in the rotated holder frame."""
    from pxr import Gf

    episode = task["episode_config"]
    yaw = float(episode["base_yaw_deg"])
    offset = Gf.Rotation(Gf.Vec3d(0, 0, 1), yaw).TransformDir(
        Gf.Vec3d(*episode["source_payload_offset_m"]),
    )
    return tuple(float(holder_position[i]) + float(offset[i]) for i in range(3))


def _belt_range(stage):
    visual = stage.GetPrimAtPath("/World/ConveyorBeltSurface")
    bounds = asset_bounds_cache().ComputeWorldBound(visual).ComputeAlignedRange()
    return bounds.GetMin(), bounds.GetMax()


def platform_reset_pose(stage, task: dict, reset: dict,
                        drop_clearance_m: float) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Return the platform center and dimensions from the seeded task reset."""
    episode = task["episode_config"]
    low, high = _belt_range(stage)
    size = tuple(map(float, episode["platform_size_m"]))
    center = (
        float((low[0] + high[0]) / 2 + reset["platform_x_offset_m"]),
        float(high[1] - size[1] / 2 - 0.02 - reset["platform_entry_phase_m"]),
        float(high[2] + size[2] / 2 + drop_clearance_m),
    )
    return center, size


def configure_conveyor_platform(stage, center: tuple[float, ...],
                                size: tuple[float, ...]) -> None:
    """Reset the dynamic platform above the belt so gravity settles it onto the belt."""
    import isaaclab.sim as sim_utils
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    platform = stage.GetPrimAtPath(PLATFORM_PATH)
    rigid_body = UsdPhysics.RigidBodyAPI(platform)
    collision = UsdPhysics.CollisionAPI(platform)
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        # Collection reset positions require a stationary tabletop support.
        sim_utils.modify_rigid_body_properties(
            "/World/BigTable", sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            stage=stage,
        )
        for prim in Usd.PrimRange(stage.GetPrimAtPath("/World/BigTable")):
            if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
                prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)
        # Sample walls retain 100-unit extents despite metre-scale cube sizes.
        # Refresh bounds without changing the physical guard dimensions.
        for belt in ("conveyor", "conveyor_01"):
            for side in ("left_wall", "right_wall"):
                wall = UsdGeom.Cube.Get(stage, f"/World/Ur10Table/{belt}/{side}")
                wall.CreateExtentAttr(UsdGeom.Boundable.ComputeExtentFromPlugins(
                    wall, Usd.TimeCode.Default()))

        translate = platform.GetAttribute("xformOp:translate")
        scale = platform.GetAttribute("xformOp:scale")
        translate.Set(Gf.Vec3d(*center))
        scale.Set(Gf.Vec3d(*size))
        rigid_body.GetKinematicEnabledAttr().Set(False)
        collision.GetCollisionEnabledAttr().Set(True)
        mass_cfg = sim_utils.MassPropertiesCfg(density=PLATFORM_DENSITY_KG_M3)
        sim_utils.define_mass_properties(str(platform.GetPath()), mass_cfg, stage=stage)


def configure_moving_asset(stage, prim_path: str, mass_kg: float | None, *,
                           solver_iterations: dict[str, int] | None = None) -> None:
    """Configure the referenced load's rigid body in the scene's session layer."""
    import isaaclab.sim as sim_utils
    from pxr import Usd

    with Usd.EditContext(stage, stage.GetSessionLayer()):
        stage.GetPrimAtPath(prim_path).SetInstanceable(False)
        body_path = str(_rigid_body_prim(stage, prim_path).GetPath())
        rigid_cfg = sim_utils.RigidBodyPropertiesCfg(
            kinematic_enabled=False, disable_gravity=False,
        )
        if solver_iterations is not None:
            # Resolve contacts between the gripper, payload and fixture within each physics step.
            rigid_cfg.solver_position_iteration_count = solver_iterations["position"]
            rigid_cfg.solver_velocity_iteration_count = solver_iterations["velocity"]
        sim_utils.modify_rigid_body_properties(body_path, rigid_cfg, stage=stage)
        if mass_kg is not None:
            mass_cfg = sim_utils.MassPropertiesCfg(mass=float(mass_kg))
            sim_utils.define_mass_properties(body_path, mass_cfg, stage=stage)


def _configure_hdmi_fixture_geometry(stage, prim_path: str, task: dict) -> None:
    """Apply the current HDMI target opening to its visual and collision meshes."""
    from pxr import Usd, UsdPhysics

    episode = task["episode_config"]
    opening = (episode["target_fixture_opening_x_m"], episode["target_fixture_opening_y_m"])
    wall_height = episode["target_fixture_wall_height_m"]
    root = stage.GetPrimAtPath(prim_path)
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        root.SetInstanceable(False)
        holder_scale = float(episode["fixture_scale"])
        import numpy as np
        import trimesh
        from pxr import UsdGeom, Vt
        from benchmark.catalog import object_asset

        source = Usd.Stage.Open(str(object_asset("hdmi_slot")))
        source_root = source.GetDefaultPrim().GetPath()
        source_visual = UsdGeom.Mesh(source.GetPrimAtPath(str(source_root) + "/mesh"))
        vertices = np.asarray(source_visual.GetPointsAttr().Get())
        outer = np.max(np.abs(vertices[:, :2]), axis=0)
        floor_top = 0.00261779735
        rim_top = float(vertices[:, 2].max())
        requested_openings = [float(value) / holder_scale for value in opening]
        height = float(wall_height) / holder_scale
        # Read the entry layer each time, so repeated setup is idempotent.
        # Keep the authored dimensions and deform visual/collision surfaces together.
        for original in source.Traverse():
            if not original.IsA(UsdGeom.Mesh):
                continue
            enabled = (original.HasAPI(UsdPhysics.CollisionAPI)
                       and UsdPhysics.CollisionAPI(original).GetCollisionEnabledAttr().Get() is not False)
            if not enabled and UsdGeom.Imageable(original).ComputeVisibility() == "invisible":
                continue
            points = np.asarray(UsdGeom.Mesh(original).GetPointsAttr().Get()).copy()
            for axis, inner in enumerate((0.003, 0.008)):
                requested = requested_openings[axis]
                distance = np.abs(points[:, axis])
                half = requested / 2
                stretched = np.where(distance <= inner, distance * half / inner,
                                     half + (distance - inner) * (outer[axis] - half)
                                     / (outer[axis] - inner))
                points[:, axis] = np.sign(points[:, axis]) * stretched
            above = points[:, 2] > floor_top
            points[above, 2] = floor_top + (points[above, 2] - floor_top) * height / (rim_top - floor_top)
            relative = original.GetPath().MakeRelativePath(source_root)
            mesh = UsdGeom.Mesh(stage.GetPrimAtPath(f"{prim_path}/Asset/{relative}"))
            mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(points.astype(np.float32)))
            mesh.CreateExtentAttr(Vt.Vec3fArray.FromNumpy(
                np.asarray([points.min(0), points.max(0)], dtype=np.float32)))
            if not enabled:
                indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
                triangles = points[indices.reshape(-1, 3)].astype(np.float64)
                # Keep the authored sliver triangles below trimesh's default area tolerance.
                normals = trimesh.util.unitize(trimesh.triangles.cross(triangles), threshold=0)
                mesh.GetNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(
                    np.repeat(normals, 3, axis=0).astype(np.float32)))
                mesh.SetNormalsInterpolation("faceVarying")


def configure_source_holder_overrides(stage, prim_path: str, task: dict) -> None:
    """Apply the source holder's explicitly authored friction override."""
    import isaaclab.sim as sim_utils
    from pxr import Usd, UsdPhysics

    episode = task["episode_config"]
    friction = (episode["source_holder_static_friction"], episode["source_holder_dynamic_friction"])
    if friction[0] is None:
        return
    root = stage.GetPrimAtPath(prim_path)
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        root.SetInstanceable(False)
        static_friction, dynamic_friction = map(float, friction)
        colliders = [prim for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies())
                     if prim.HasAPI(UsdPhysics.CollisionAPI)]
        material_path = f"{prim_path}/TacMindPhysicsMaterial"
        material_cfg = sim_utils.RigidBodyMaterialCfg(
            static_friction=static_friction,
            dynamic_friction=dynamic_friction,
            restitution=0.0,
            friction_combine_mode="min",
            restitution_combine_mode="min",
        )
        with sim_utils.use_stage(stage):
            material_cfg.func(material_path, material_cfg)
            for collider in colliders:
                sim_utils.bind_physics_material(
                    str(collider.GetPath()), material_path, stage=stage,
                )


def configure_conveyor_motor(stage, speed_mps: float) -> None:
    """Drive the physical belt along its slider, leaving carried bodies to PhysX contacts."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics
    import isaaclab.sim as sim_utils

    speed_mps = float(speed_mps)
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        path = "/World/ConveyorBeltPhysics"
        joint_path = "/World/ConveyorBeltSlider"
        body = stage.GetPrimAtPath(path)
        if not body:
            low, high = _belt_range(stage)
            center = tuple(float((low[i] + high[i]) / 2) for i in range(3))
            size = tuple(float(high[i] - low[i]) for i in range(3))
            cfg = sim_utils.CuboidCfg(
                size=size,
                rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True),
                mass_props=sim_utils.MassPropertiesCfg(mass=10.0),
                collision_props=sim_utils.CollisionPropertiesCfg(),
                physics_material=sim_utils.RigidBodyMaterialCfg(
                    static_friction=0.6, dynamic_friction=0.5, restitution=0.0,
                ),
            )
            with sim_utils.use_stage(stage):
                body = cfg.func(path, cfg, translation=center)
            geometry = stage.GetPrimAtPath(f"{path}/geometry/mesh")
            UsdGeom.Imageable(geometry).CreateVisibilityAttr(UsdGeom.Tokens.invisible)
            joint = UsdPhysics.PrismaticJoint.Define(stage, joint_path)
            joint.CreateBody1Rel().SetTargets([Sdf.Path(path)])
            joint.CreateAxisAttr(UsdPhysics.Tokens.y)
            joint.CreateLocalPos0Attr(Gf.Vec3f(*center))
            joint.CreateLocalPos1Attr(Gf.Vec3f(0.0, 0.0, 0.0))
            joint.CreateLowerLimitAttr(-1.0)
            joint.CreateUpperLimitAttr(1.0)
            drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "linear")
            drive.CreateStiffnessAttr(0.0)
            drive.CreateDampingAttr(100000.0)
            drive.CreateMaxForceAttr(100000.0)
        joint = UsdPhysics.PrismaticJoint.Get(stage, joint_path)
        UsdPhysics.DriveAPI.Get(joint.GetPrim(), "linear").GetTargetVelocityAttr().Set(-speed_mps)


def sample_dynamic_reset(task: dict, seed: int) -> dict:
    """Sample the task's authored belt speed and placement ranges reproducibly."""
    episode = task["episode_config"]
    moving = moving_asset_role(task)
    rng = random.Random(seed)

    def xy(bounds):
        return tuple(rng.uniform(*bounds[axis]) for axis in ("x", "y"))

    reset = {
        "belt_speed_mps": rng.uniform(*episode["belt_speed_range_mps"]),
        "platform_x_offset_m": rng.uniform(*episode["platform_x_offset_range_m"]),
        "platform_entry_phase_m": rng.uniform(*episode["platform_entry_phase_range_m"]),
        "moving_asset_xy_jitter_m": xy(episode["moving_asset_xy_jitter_range_m"]),
    }
    if moving == "fixture":
        reset["table_payload_xy"] = (None if bool(episode["in_hand_reset"])
                                     else xy(episode["payload_position_range_m"]))
    else:
        reset["table_fixture_xy"] = xy(episode["fixture_position_range_m"])
    return reset


@contextmanager
def settling_physics(env):
    """Resolve thin contacts during settling at the recorded control and render rates."""
    factor = env.cfg.dynamic_settle_substeps
    if factor == 1:
        yield
        return
    dt, decimation = env.cfg.sim.dt, env.cfg.decimation
    render_interval = env.cfg.sim.render_interval
    try:
        env.cfg.sim.dt = dt / factor
        env.cfg.decimation = decimation * factor
        env.cfg.sim.render_interval = render_interval * factor
        env.sim.set_simulation_dt(physics_dt=dt / factor, rendering_dt=dt * render_interval)
        yield
    finally:
        env.cfg.sim.dt, env.cfg.decimation = dt, decimation
        env.cfg.sim.render_interval = render_interval
        env.sim.set_simulation_dt(physics_dt=dt, rendering_dt=dt * render_interval)


def bind_dynamic_reset(env, task, reset, paths):
    """Retain authored initial states, never an episode's final physical poses."""
    env.dynamic_reset_context = (task, reset, paths, {
        name: asset.data.default_root_state.clone()
        for name, asset in env.scene.rigid_objects.items()
    })


def _platform_offset(platform_pose, mounted_position):
    from pxr import Gf

    displacement = Gf.Vec3d(*(mounted_position - platform_pose[:3]).tolist())
    orientation = Gf.Quatd(*platform_pose[3:7].tolist())
    return orientation.GetInverse().Transform(displacement)


def _reset_platform_mount(env, episode):
    mount = PLATFORM_MOUNTS.get(episode["carrier_mount"])
    if mount is None:
        return

    from pxr import Gf, Usd, UsdPhysics

    role, joint_path = mount
    platform = env.scene["platform"].data.default_root_state[0]
    mounted = env.scene[role].data.default_root_state[0]
    local = _platform_offset(platform, mounted[:3])
    # The joint is authored on a scaled platform cube. Its anchor is in local USD units.
    anchor = Gf.Vec3f(*(value / size for value, size in zip(local, episode["platform_size_m"])))
    stage = env.sim.stage
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        UsdPhysics.FixedJoint.Get(stage, joint_path).GetLocalPos0Attr().Set(anchor)


def settled_platform_mount(env, episode):
    """Verify the bolted body's physical position against the seeded reset in platform coordinates."""
    mount = PLATFORM_MOUNTS.get(episode["carrier_mount"])
    if mount is None:
        return None
    role, _ = mount
    platform = env.scene["platform"].data
    mounted = env.scene[role].data
    expected = _platform_offset(platform.default_root_state[0], mounted.default_root_state[0, :3])
    measured = _platform_offset(platform.root_state_w[0], mounted.root_pos_w[0])
    error = (measured - expected).GetLength()
    # A bolted body has zero translational freedom after the landing interval.
    if not math.isfinite(error) or error > 0.001:
        raise RuntimeError(f"Seed {env.cfg.seed} {role} mount differs from its reset by {error:.6f} m: "
                           f"expected {expected}, measured {measured}")
    return {"role": role, "expected_local_m": list(expected), "measured_local_m": list(measured)}


def prepare_dynamic_reset(env, seed):
    """Resample the original layout before native reset of bodies and sensors."""
    task, initial, paths, states = env.dynamic_reset_context
    reset = sample_dynamic_reset(task, seed)
    moving = moving_asset_role(task)

    def xy_delta(key):
        current, original = reset[key], initial[key]
        return current[0] - original[0], current[1] - original[1]

    platform_delta = (
        reset["platform_x_offset_m"] - initial["platform_x_offset_m"],
        initial["platform_entry_phase_m"] - reset["platform_entry_phase_m"], 0.0)
    jitter_x, jitter_y = xy_delta("moving_asset_xy_jitter_m")
    moving_delta = (platform_delta[0] + jitter_x, platform_delta[1] + jitter_y, 0.0)
    offsets = {"conveyor": (0.0, 0.0, 0.0), "platform": platform_delta, moving: moving_delta}
    if moving == "object":
        offsets["source_holder"] = moving_delta
    key = "table_payload_xy" if moving == "fixture" else "table_fixture_xy"
    table_delta = (*xy_delta(key), 0.0) if reset[key] is not None else (0.0, 0.0, 0.0)
    for name, state in states.items():
        root_state = env.scene[name].data.default_root_state
        root_state.copy_(state)
        root_state[:, :3] += state.new_tensor(offsets.get(name, table_delta))
    _reset_platform_mount(env, task["episode_config"])
    configure_conveyor_motor(env.sim.stage, reset["belt_speed_mps"])
    env.cfg.seed = seed
    env.reset_fixture_motion()
    env.episode_start_step = None
    return reset, paths


def _table_top_z(stage) -> float:
    from pxr import Usd, UsdPhysics

    table = stage.GetPrimAtPath("/World/BigTable")
    bounds = asset_bounds_cache(include_guides=True)
    tops = [float(bounds.ComputeWorldBound(prim).ComputeAlignedRange().GetMax()[2])
            for prim in Usd.PrimRange(table, Usd.TraverseInstanceProxies())
            if prim.HasAPI(UsdPhysics.CollisionAPI)
            and UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()]
    return max(tops)


def _place_asset(stage, path: str, asset, position, scale, *, yaw=None):
    """Reference an asset in the current edit target and return its placement prim."""
    from pxr import Gf, UsdGeom

    xform = UsdGeom.Xform.Define(stage, path)
    xform.AddTranslateOp().Set(Gf.Vec3d(*position))
    if yaw is not None:
        xform.AddRotateZOp().Set(yaw)
    xform.AddScaleOp().Set(Gf.Vec3d(*scale))
    reference = UsdGeom.Xform.Define(stage, f"{path}/Asset")
    reference.GetPrim().GetReferences().AddReference(str(asset.resolve()))
    return xform.GetPrim()


def prepare_dynamic_preview(stage, task: dict, drop_clearance_m: float, *, reset: dict) -> None:
    """Place the moving fixture or payload and its source holder on the conveyor."""
    from pxr import Usd
    from benchmark.catalog import object_asset
    from benchmark.scene.visuals import apply_dynamic_material

    episode = task["episode_config"]
    role = moving_asset_role(task)
    platform_pos, size = platform_reset_pose(stage, task, reset, drop_clearance_m)
    platform_top = platform_pos[2] + size[2] / 2
    jitter = reset["moving_asset_xy_jitter_m"]
    x = platform_pos[0] + float(episode.get("moving_asset_x_offset_m", 0.0)) + jitter[0]
    y = platform_pos[1] + jitter[1]

    if role == "fixture":
        kind = "fixture"
        yaw = episode["fixture_yaw_deg"]
        clearance = episode["fixture_mount_clearance_m"]
        holder_type = solver = None
    else:
        kind = "payload"
        yaw = episode["base_yaw_deg"]
        clearance = 0.002
        holder_type = episode["source_holder_type"]
        solver = episode.get("held_payload_solver_iterations")
    asset = object_asset(episode[f"{kind}_asset_type"])
    scale = dynamic_asset_scale(task, role)
    if holder_type:
        mounted_asset = object_asset(holder_type)
        mount_scale = (float(episode["source_holder_scale"]),) * 3
    else:
        mounted_asset, mount_scale = asset, scale
    min_z = asset_minimum_z(Usd.Stage.Open(str(mounted_asset)))
    mount_pos = (x, y, platform_top - min_z * mount_scale[2] + clearance)
    asset_pos = dynamic_source_payload_position(task, mount_pos) if holder_type else mount_pos

    with Usd.EditContext(stage, stage.GetSessionLayer()):
        configure_conveyor_platform(stage, platform_pos, size)
        if holder_type:
            _place_asset(stage, MOVING_SOURCE_HOLDER_PATH, mounted_asset, mount_pos, mount_scale, yaw=float(yaw))
            configure_moving_asset(stage, MOVING_SOURCE_HOLDER_PATH, episode.get("source_holder_mass_kg"))
            configure_source_holder_overrides(stage, MOVING_SOURCE_HOLDER_PATH, task)
        _place_asset(stage, MOVING_ASSET_PATH, asset, asset_pos, scale, yaw=yaw)
        configure_moving_asset(stage, MOVING_ASSET_PATH, episode.get(f"{kind}_mass_kg"),
                               solver_iterations=solver)
        apply_dynamic_material(stage, MOVING_ASSET_PATH, episode[f"{kind}_instances"][0]["material"])


def _place_table_asset(stage, task: dict, reset: dict, role: str, path: str, *, appearance: str,
                       asset_type: str | None = None, scale=None,
                       position=None, dynamic: bool = True) -> tuple[float, ...]:
    from pxr import Sdf, Usd, UsdGeom, UsdPhysics
    from benchmark.catalog import object_asset
    from benchmark.scene.visuals import apply_dynamic_material

    episode = task["episode_config"]
    asset_type = asset_type or episode[
        "payload_asset_type" if role == "object" else "fixture_asset_type"]
    asset_path = object_asset(asset_type)
    asset_layer = Sdf.Layer.FindOrOpen(str(asset_path))
    if asset_layer is None:
        raise FileNotFoundError(asset_path)
    scale = dynamic_asset_scale(task, role) if scale is None else tuple(map(float, scale))
    yaw = float(episode["base_yaw_deg" if role == "object" else "fixture_yaw_deg"])
    if position is None:
        asset_stage = Usd.Stage.Open(asset_layer)
        xy = reset["table_payload_xy" if role == "object" else "table_fixture_xy"]
        clearance = float(episode["base_mount_clearance_m"])
        position = (float(xy[0]), float(xy[1]),
                    _table_top_z(stage) - asset_minimum_z(asset_stage) * scale[2] + clearance)
    else:
        position = tuple(map(float, position))

    root = _place_asset(stage, path, asset_path, position, scale, yaw=yaw)
    if dynamic:
        mass = episode["payload_mass_kg" if role == "object" else "fixture_mass_kg"]
        solver = episode.get("held_payload_solver_iterations") if role == "object" else None
        configure_moving_asset(stage, path, mass, solver_iterations=solver)
    elif asset_type in {"test_tube_base", "test_tube_hole_slot"}:
        # Kinematic fixtures support exact triangle meshes; keep payloads on SDF.
        # This avoids unstable GPU SDF/SDF settling without simplifying the bore or tip.
        for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
            if prim.IsA(UsdGeom.Mesh) and prim.HasAPI(UsdPhysics.CollisionAPI):
                UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("none")

    apply_dynamic_material(stage, path, appearance)
    return position


def _place_table_source_assembly(stage, task: dict, reset: dict,
                                 holder_path: str, payload_path: str) -> None:
    episode = task["episode_config"]
    holder_type = episode["source_holder_type"]
    holder_scale = float(episode["source_holder_scale"])
    appearance = episode["source_fixture_instances"][0]["material"]
    holder_position = _place_table_asset(
        stage, task, reset, "object", holder_path,
        asset_type=holder_type, scale=(holder_scale,) * 3,
        dynamic=False, appearance=appearance,
    )
    configure_source_holder_overrides(stage, holder_path, task)
    payload_position = dynamic_source_payload_position(task, holder_position)
    _place_table_asset(stage, task, reset, "object", payload_path,
                       position=payload_position,
                       appearance=episode["payload_instances"][0]["material"])


def _rigid_body_prim(stage, path: str):
    from pxr import Usd, UsdPhysics

    for prim in Usd.PrimRange(stage.GetPrimAtPath(path), Usd.TraverseInstanceProxies()):
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            return prim
    raise IndexError(f"No rigid body under {path}")


def _create_fixed_joint(stage, joint_path: str, body0_path: str, body1_path: str) -> None:
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    body0 = _rigid_body_prim(stage, body0_path)
    body1 = _rigid_body_prim(stage, body1_path)
    transforms = UsdGeom.XformCache()
    body0_pose = transforms.GetLocalToWorldTransform(body0)
    body1_pose = transforms.GetLocalToWorldTransform(body1)
    body0_rotation = Gf.Transform(body0_pose).GetRotation().GetQuat()
    body1_rotation = Gf.Transform(body1_pose).GetRotation().GetQuat()

    anchor = body1_pose.ExtractTranslation()
    local_anchor = body0_pose.GetInverse().Transform(anchor)
    local_rotation = body0_rotation.GetInverse() * body1_rotation
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        joint = UsdPhysics.FixedJoint.Define(stage, joint_path)
        joint.CreateBody0Rel().SetTargets([body0.GetPath()])
        joint.CreateBody1Rel().SetTargets([body1.GetPath()])
        joint.CreateLocalPos0Attr().Set(Gf.Vec3f(local_anchor))
        joint.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0))
        joint.CreateLocalRot0Attr().Set(Gf.Quatf(local_rotation))
        joint.CreateLocalRot1Attr().Set(Gf.Quatf(1.0))
        joint.CreateJointEnabledAttr().Set(True)
        joint.CreateCollisionEnabledAttr().Set(False)


def _rigid_root_pose(stage, path: str):
    return _world_pose(_rigid_body_prim(stage, path))


def _world_pose(prim):
    from pxr import Gf, UsdGeom

    transform = UsdGeom.XformCache().GetLocalToWorldTransform(prim)
    position = transform.ExtractTranslation()
    rotation = Gf.Transform(transform).GetRotation().GetQuat()
    return (tuple(float(position[i]) for i in range(3)),
            (float(rotation.GetReal()),
             *(float(rotation.GetImaginary()[i]) for i in range(3))))


def _seating_metrics(stage, paths, *, scene=None, holder_role="source_holder", measure_socket_floor=False) -> dict:
    """Measure insertion and separation using the actual collision meshes."""
    import numpy as np
    import trimesh
    from pxr import Usd, UsdGeom, UsdPhysics
    from benchmark.scene.collision_geometry import mesh_geometry

    cache = UsdGeom.XformCache()
    meshes, frames = {}, {}
    for role in ("object", holder_role):
        path = paths[role]
        position, quaternion = _rigid_root_pose(stage, path)
        authored = trimesh.transformations.quaternion_matrix(quaternion)
        authored[:3, 3] = position
        world_to_body = np.linalg.inv(authored)
        if scene is None:
            frames[role] = authored
        else:
            body = scene[role].data
            frames[role] = trimesh.transformations.quaternion_matrix(body.root_quat_w[0].tolist())
            frames[role][:3, 3] = body.root_pos_w[0].tolist()
        parts = []
        for prim in Usd.PrimRange(stage.GetPrimAtPath(path), Usd.TraverseInstanceProxies()):
            if (not prim.IsA(UsdGeom.Mesh) or not prim.HasAPI(UsdPhysics.CollisionAPI)
                    or UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is False):
                continue
            mesh = mesh_geometry(prim)
            mesh.apply_transform(world_to_body @ np.asarray(cache.GetLocalToWorldTransform(prim)).T)
            parts.append(mesh)
        if not parts:
            raise RuntimeError(f"No collision meshes found at {path}")
        meshes[role] = trimesh.util.concatenate(parts)
    holder, payload = meshes[holder_role], meshes["object"]
    if not holder.is_watertight or not holder.is_winding_consistent:
        raise RuntimeError(f"{paths[holder_role]} requires closed, consistently oriented collision geometry")
    # Both meshes are body-local. Measure the payload in the holder's current frame.
    payload.apply_transform(np.linalg.inv(frames[holder_role]) @ frames["object"])
    probes = np.concatenate((payload.vertices, payload.triangles_center))
    # At the socket rim a single adjacent face cannot tell which side of the solid a point occupies.
    signed = trimesh.proximity.signed_distance(holder, probes)
    metrics = {"insertion_depth_m": float(holder.bounds[1, 2] - payload.bounds[0, 2]),
               "support_distance_m": float(np.abs(signed).min()),
               "penetration_m": float(signed.max(initial=0.0))}
    if measure_socket_floor:
        # Signed point distances alone can miss a tip that has crossed a thin floor.
        hits, _, _ = holder.ray.intersects_location([[0., 0., holder.bounds[1, 2] + .001]],
                                                    [[0., 0., -1.]])
        if not len(hits):
            raise RuntimeError(f"No socket floor on the HDMI insertion axis at {paths[holder_role]}")
        metrics["floor_penetration_m"] = max(0., float(hits[:, 2].max() - payload.bounds[0, 2]))
    return metrics


def _verify_source_seating(stage, paths, scene=None) -> dict:
    """Require an inserted source payload with real collider support, not just a joint."""
    from benchmark.tasks.success import GoalNotReached

    metrics = _seating_metrics(stage, paths, scene=scene)
    if not all(math.isfinite(value) for value in metrics.values()):
        raise RuntimeError(f"Source payload has invalid seating metrics: {metrics}")
    if (metrics["insertion_depth_m"] < 0.002
            or metrics["support_distance_m"] > 0.001
            or metrics["penetration_m"] > 0.001):
        raise GoalNotReached(f"Source payload is not seated in its holder: {metrics}")
    return metrics


def _verify_target_insertion(env, target_name, goal) -> dict:
    """Check the payload tip against the rim, base and walls of this live socket."""
    from benchmark.tasks.success import GoalNotReached

    paths = {role: env.scene[role].root_physx_view.prim_paths[0] for role in ("object", target_name)}
    metrics = _seating_metrics(env.sim.stage, paths, scene=env.scene, holder_role=target_name,
                               measure_socket_floor=True)
    if not all(math.isfinite(value) for value in metrics.values()):
        raise RuntimeError(f"Payload has not physically entered its target: {metrics}")
    if (metrics["insertion_depth_m"] < goal["min_insertion_depth_m"]
            or max(metrics["penetration_m"], metrics["floor_penetration_m"]) > goal["max_penetration_m"]):
        raise GoalNotReached(f"Payload has not physically entered its target: {metrics}")
    return metrics


def _prepare_dynamic_scene(stage, task: dict, reset: dict, *,
                           include_held_payload: bool,
                           drop_clearance_m: float) -> dict[str, str | None]:
    from pxr import Usd
    from benchmark.catalog import object_asset
    from benchmark.scene.visuals import apply_dynamic_material

    episode = task["episode_config"]
    roles = dynamic_scene_roles(task)
    prepare_dynamic_preview(stage, task, drop_clearance_m=drop_clearance_m, reset=reset)
    moving_fixture = roles["moving"] == "fixture"
    if moving_fixture:
        fixture_path = MOVING_ASSET_PATH
        object_path = "/World/TacDynamicTablePayload" if roles["tabletop"] else "/World/TacDynamicHeldPayload"
    else:
        object_path, fixture_path = MOVING_ASSET_PATH, "/World/TacDynamicTableFixture"
    holder_path = None
    if roles["source_holder"]:
        holder_path = "/World/TacDynamicTableSourceHolder" if moving_fixture else MOVING_SOURCE_HOLDER_PATH
    robot_path = "/World/FrankaArm"

    with Usd.EditContext(stage, stage.GetSessionLayer()):
        if "gsmini_pad_contact_stiffness_n_m" in episode:
            pad_material = stage.GetPrimAtPath(f"{robot_path}/PhysicsMaterial")
            pad_material.GetAttribute("physxMaterial:compliantContactStiffness").Set(
                episode["gsmini_pad_contact_stiffness_n_m"])
        if "gsmini_housing_rest_offsets_m" in episode:
            _set_housing_rest_offsets(stage, robot_path, episode["gsmini_housing_rest_offsets_m"])
        if roles["tabletop"] == "object":
            if holder_path:
                _place_table_source_assembly(stage, task, reset, holder_path, object_path)
            else:
                _place_table_asset(stage, task, reset, "object", object_path,
                                   appearance=episode["payload_instances"][0]["material"])
        if roles["static_fixture"] == "fixture":
            _place_table_asset(stage, task, reset, "fixture", fixture_path,
                               dynamic=False, appearance=episode["fixture_instances"][0]["material"])
        if episode["fixture_asset_type"] == "hdmi_slot":
            _configure_hdmi_fixture_geometry(stage, fixture_path, task)
        if include_held_payload and moving_fixture and roles["tabletop"] is None:
            position = (0.0, 0.0, _table_top_z(stage) + 0.25)
            _place_asset(stage, object_path, object_asset(episode["payload_asset_type"]),
                         position, dynamic_asset_scale(task, "object"))
            configure_moving_asset(stage, object_path, episode["payload_mass_kg"],
                                   solver_iterations=episode.get("held_payload_solver_iterations"))
            apply_dynamic_material(stage, object_path, episode["payload_instances"][0]["material"])
        if moving_fixture and episode["carrier_mount"] == "bolted_fixture":
            _create_fixed_joint(stage, PLATFORM_FIXTURE_JOINT_PATH, PLATFORM_PATH, fixture_path)
        if not moving_fixture and holder_path and episode["carrier_mount"] == "bolted_source_holder":
            _create_fixed_joint(stage, PLATFORM_SOURCE_HOLDER_JOINT_PATH, PLATFORM_PATH, holder_path)

    paths = {
        "object": object_path,
        "fixture": fixture_path,
        "platform": PLATFORM_PATH,
        "source_holder": holder_path,
        "robot": robot_path,
        "table": "/World/BigTable",
        "_robot_pose": _world_pose(stage.GetPrimAtPath(robot_path)),
    }
    if "_eval_object_scale" in task:
        assets = (object_path, fixture_path, holder_path)
        from benchmark.scene.collision_geometry import scale_collision_offsets
        scale_collision_offsets(stage, filter(None, assets), task["_eval_object_scale"])
    if holder_path:
        _verify_source_seating(stage, paths)
    return paths


def _dynamic_obstacle_paths(paths):
    return {
        "Table": paths["table"],
        "Conveyor": "/World/ConveyorBeltPhysics",
        **{f"{belt}_{side}": f"/World/Ur10Table/{belt}/{side}"
           for belt in ("conveyor", "conveyor_01")
           for side in ("left_wall", "right_wall")},
        **{name: paths[name] for name in ("object", "fixture", "platform", "source_holder")
           if paths[name] is not None},
    }


def _make_env_cfg(seed: int, task: dict, stage, paths: dict[str, str | None], *, recorded_contract=None):
    from benchmark.backends.gsmini.sensors import FrankaGsminiLiftEnvCfg, configure_contact_sensors
    from benchmark.backends.gsmini.environment import _configure_dynamic_env_cfg, _configure_in_hand_joints, _remap_robot_paths
    cfg = FrankaGsminiLiftEnvCfg()
    episode = task["episode_config"]
    # Resolve the thin moving supports before the first scored action.
    resized_key = episode["object_family"] == "key" and task.get("_eval_object_scale", 1.0) < 1.0
    thin_support = episode["carrier_mount"] == "bolted_source_holder" and (episode["object_family"] == "tube" or resized_key)
    # The staged USB descends to within half a millimetre of the belt.
    staged_descent = "pregrasp_fingertip_height" in episode["in_hand_reset"]
    cfg.dynamic_settle_substeps = 4 if thin_support or staged_descent else 1
    conveyor_reset = (recorded_contract or {}).get("conveyor_reset", "registered_rigid_body")
    _configure_dynamic_env_cfg(cfg, seed, task, stage, paths, _rigid_root_pose,
                               conveyor_reset=conveyor_reset)

    if bool(episode["in_hand_reset"]):
        reset_task = {"reset_contract": episode["in_hand_reset"]}
        _configure_in_hand_joints(cfg.scene.robot.init_state.joint_pos, reset_task)
        if episode["object_family"] == "bulb":
            cfg.actions.gripper_action.close_command_expr = {
                "panda_finger_joint.*": float(episode["in_hand_reset"]["gripper_joint_pos"])}
    _remap_robot_paths(
        cfg.scene, ("ee_frame", "agentview", "wristview", "gsmini_left", "gsmini_right"),
        paths["robot"],
    )
    if recorded_contract is not None:
        from benchmark.contracts import configure_recorded_environment
        configure_recorded_environment(cfg, recorded_contract)
    payload_body_path = str(_rigid_body_prim(stage, paths["object"]).GetPath())
    # RigidObject resolves descendants, while FOTS requires the body itself.
    configure_contact_sensors(cfg, [payload_body_path], robot_path=paths["robot"],
                              marker_target_path=payload_body_path)
    # This suite reuses an authored robot (spawn=None), so spawning cannot enable reports.
    from pxr import Usd
    from isaaclab.sim import activate_contact_sensors
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        activate_contact_sensors(paths["robot"], stage=stage)

    return cfg


def _load_dynamic_stage(app, task: dict):
    import isaaclab.sim as sim_utils
    from isaacsim.core.utils.stage import is_stage_loading
    from benchmark.catalog import scene_asset

    path = scene_asset(task)
    if not sim_utils.open_stage(str(path)):
        raise RuntimeError(f"Could not open TacDynamic scene: {path}")
    robot_path = "/World/FrankaArm"
    from benchmark.scene.visuals import expand_robot_visual_instances

    # Expand visual references before the first Hydra update, while physics
    # is stopped. The loaded GSmini payload's collision instances are retained.
    stage = sim_utils.get_current_stage()
    if stage.GetPrimAtPath(robot_path).IsValid():
        expand_robot_visual_instances(stage, robot_path)
    for _ in range(120):
        app.update()
        stage = sim_utils.get_current_stage()
        if is_stage_loading() or not stage.GetPrimAtPath(robot_path).IsValid():
            continue
        ready = all(stage.GetPrimAtPath(f"{robot_path}/{part}").IsValid()
                    for part in ("panda_link0/panda_joint1", "panda_hand"))
        if ready:
            # A delayed payload may only become available during app.update().
            expand_robot_visual_instances(stage, robot_path)
            configure_gsmini_pad_material(stage, robot_path)
            return stage
    raise RuntimeError(f"TacDynamic scene or robot payload failed to load: {path}")

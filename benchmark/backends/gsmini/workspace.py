# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Collision geometry and grasp poses for GSmini planning."""

import weakref
from copy import deepcopy
from functools import cache


class _CollisionWorldCache(dict):
    """Weak-referenceable state for the native USD notice subscription."""


def _collision_body_data(env):
    """Expose measured link frames as well as independently simulated bodies."""
    from types import SimpleNamespace

    result = {obj.root_physx_view.prim_paths[0]: obj.data
              for obj in env.scene.rigid_objects.values()}
    for obj in env.scene.articulations.values():
        positions, rotations = obj.data.body_pos_w, obj.data.body_quat_w
        for index, path in enumerate(obj.root_physx_view.link_paths[0]):
            result[path] = SimpleNamespace(root_pos_w=positions[:, index],
                                           root_quat_w=rotations[:, index])
    return result


def read_collision_world(env, obstacle_names=("Table",), *,
                         robot_link_path="/World/envs/env_0/Robot/panda_link0",
                         obstacle_paths=None):
    """Cache geometry while refreshing measured rigid-body poses on every read."""
    from pxr import Gf, Sdf, Tf, Usd, UsdGeom

    source = env.sim.stage
    state = env._collision_world_cache
    if state is None or state["stage"] != source:
        if state is not None:
            state["notice"].Revoke()
        state = _CollisionWorldCache(stage=source, entries={}, revision=0, token=object())
        cache_ref = weakref.ref(state)

        def invalidate(notice, sender):
            # Resetting a drive, a joint frame or the clock does not change a
            # collider's shape. Body poses are refreshed from PhysX on every read.
            # Keep all other authored edits conservative, including composition.
            if not notice.GetResyncedPaths():
                for path in notice.GetChangedInfoOnlyPaths():
                    if (path == Sdf.Path.absoluteRootPath and set(notice.GetChangedFields(path))
                            <= {"timeCodesPerSecond", "framesPerSecond"}):
                        continue
                    if path.IsPropertyPath() and path.name in {
                            "physics:localPos0", "drive:linear:physics:targetVelocity",
                            "physxScene:timeStepsPerSecond"}:
                        continue
                    break
                else:
                    return
            cache_state = cache_ref()
            if cache_state is not None:
                cache_state["entries"].clear()
                cache_state["revision"] += 1

        state["notice"] = Tf.Notice.Register(Usd.Notice.ObjectsChanged, invalidate, source)
        state["callback"] = invalidate  # Tf keeps only a weak reference to Python callbacks.
        weakref.finalize(state, state["notice"].Revoke)
        env._collision_world_cache = state
    paths = (tuple(obstacle_paths) if obstacle_paths is not None else
             tuple(f"/World/envs/env_0/{name}" for name in obstacle_names))
    if not paths:
        from curobo.scene import Scene

        world = Scene()
        world._geometry_version = (state["token"], state["revision"])
        return world
    key = (paths, robot_link_path)
    cached = state["entries"].get(key)
    if cached is not None:
        template, offsets, version = cached
        if not offsets:
            world = deepcopy(template)
            world._geometry_version = version
            return world
    rigid_data = _collision_body_data(env)

    @cache
    def body_pose(body):
        data = rigid_data[body]
        return _collision_pose_matrix([*data.root_pos_w[0].tolist(),
                                       *data.root_quat_w[0].tolist()])

    base = UsdGeom.XformCache().GetLocalToWorldTransform(source.GetPrimAtPath(robot_link_path))
    if key not in state["entries"]:
        template = _read_collision_geometry(env, paths, rigid_data, robot_link_path=robot_link_path)
        offsets = {}
        for obstacle in template.objects:
            body = obstacle.name
            while body and body not in rigid_data:
                body = body.rpartition("/")[0]
            if body:
                offsets[obstacle.name] = (body, _collision_pose_matrix(obstacle.pose)
                                         * base * body_pose(body).GetInverse())
        state["entries"][key] = (template, offsets, (state["token"], state["revision"]))
    template, offsets, version = state["entries"][key]
    world = deepcopy(template)
    inverse_base = base.GetInverse()
    for obstacle in world.objects:
        if obstacle.name not in offsets:
            continue
        body, offset = offsets[obstacle.name]
        transform = Gf.Transform(offset * body_pose(body) * inverse_base)
        quaternion = transform.GetRotation().GetQuat()
        obstacle.pose = [*transform.GetTranslation(), quaternion.GetReal(), *quaternion.GetImaginary()]
    world._geometry_version = version
    return world


def _collision_pose_matrix(pose):
    from pxr import Gf

    transform = Gf.Transform()
    transform.SetTranslation(Gf.Vec3d(*pose[:3]))
    transform.SetRotation(Gf.Rotation(Gf.Quatd(pose[3], Gf.Vec3d(*pose[4:]))))
    return transform.GetMatrix()


def update_collision_world(planner, world):
    """Refresh native GPU obstacle caches and invalidate the planner's graph paths."""
    from curobo.types import Pose

    version = world._geometry_version
    checker = planner.scene_collision_checker
    if planner._collision_geometry_version == version:
        cached_names = checker.get_obstacle_names()
        names = {obstacle.name for obstacle in world.objects}
        if names.issubset(cached_names):
            for name in cached_names:
                checker.enable_obstacle(name, enable=name in names)
            for obstacle in world.objects:
                checker.update_obstacle_pose(obstacle.name, Pose.from_list(obstacle.pose, planner.device_cfg))
            checker.scene_model = world
            if planner.graph_planner is not None:
                planner.graph_planner.reset_buffer()
            return
    elif checker.data.meshes is not None:
        # load_collision_model retains same-name Warp meshes by default.
        # A changed USD revision may include new vertices or inherited scale.
        checker.data.meshes.clear(clear_warp_cache=True)
    planner.update_world(world)
    planner._collision_geometry_version = version


def _read_collision_geometry(env, paths, rigid_data, *, robot_link_path):
    """Read fixture collisions in robot coordinates without modifying simulation USD."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics
    from isaaclab.sim import make_uninstanceable
    # cuRobo currently exposes its USD reader only through this module.
    from curobo._src.util.usd_scene_parser import UsdSceneParser

    source = env.sim.stage
    mask = Usd.StagePopulationMask([*paths, robot_link_path]).GetIntersection(
        source.GetPopulationMask())
    # Compose only the requested subtrees before flattening. Retain the live
    # stage's composition state; all pose/instance edits stay in the clone.
    selected = Usd.Stage.OpenMasked(
        source.GetRootLayer(), source.GetSessionLayer(), source.GetPathResolverContext(),
        mask, Usd.Stage.LoadNone,
    )
    selected.MuteAndUnmuteLayers(source.GetMutedLayers(), [])
    selected.SetLoadRules(source.GetLoadRules())
    planning_stage = Usd.Stage.Open(selected.Flatten())
    enabled_colliders = set()
    for path in paths:
        if not planning_stage.GetPrimAtPath(path):
            raise ValueError(f"Missing collision obstacle: {path}")
        make_uninstanceable(path, stage=planning_stage)
        for prim in Usd.PrimRange(planning_stage.GetPrimAtPath(path)):
            prim_path = str(prim.GetPath())
            collider = UsdPhysics.CollisionAPI(prim)
            if collider and collider.GetCollisionEnabledAttr().Get():
                enabled_colliders.add(prim_path)
            data = rigid_data.get(prim_path)
            if data is None:
                continue
            position = data.root_pos_w[0].tolist()
            w, x, y, z = data.root_quat_w[0].tolist()
            # PhysX/Fabric poses can differ from the authored USD after settling.
            # Update only the planning clone, retaining the mesh's world scale.
            transform = Gf.Transform(UsdGeom.XformCache().GetLocalToWorldTransform(prim))
            transform.SetTranslation(Gf.Vec3d(*position))
            transform.SetRotation(Gf.Rotation(Gf.Quatd(w, Gf.Vec3d(x, y, z))))
            xform = UsdGeom.Xformable(prim)
            xform.MakeMatrixXform().Set(transform.GetMatrix())
            xform.SetResetXformStack(True)
    for prim in planning_stage.Traverse():
        # cuRobo imports geometric primitives. Preserve the transforms of visual
        # parents while exposing only the exact enabled shapes in the clone.
        if prim.IsA(UsdGeom.Gprim) and str(prim.GetPath()) not in enabled_colliders:
            prim.SetTypeName("Xform")
        elif prim.IsA(UsdGeom.Cube) and prim.GetAttribute("xformOp:scale").Get() is None:
            # The reader requires this attribute even for default/matrix transforms.
            # Leave it out of xformOpOrder so the actual transform is unchanged.
            prim.CreateAttribute("xformOp:scale", Sdf.ValueTypeNames.Double3).Set(Gf.Vec3d(1))
        elif prim.IsA(UsdGeom.Mesh) and any(n > 4 for n in UsdGeom.Mesh(prim).GetFaceVertexCountsAttr().Get()):
            from benchmark.scene.collision_geometry import triangulate_planning_mesh
            triangulate_planning_mesh(prim)
    reader = UsdSceneParser()
    reader.load_stage(planning_stage)
    world = reader.get_obstacles_from_stage(reference_prim_path=robot_link_path)
    # The cuRobo USD reader uses only a Cube's local scale for its dimensions.
    # Include inherited scale so planning agrees with the physical collider.
    cache = UsdGeom.XformCache()
    for cuboid in world.cuboid:
        prim = planning_stage.GetPrimAtPath(cuboid.name)
        scale = Gf.Transform(cache.GetLocalToWorldTransform(prim)).GetScale()
        size = UsdGeom.Cube(prim).GetSizeAttr().Get()
        cuboid.dims = [abs(float(value)) * size for value in scale]
    if not world.mesh and not world.cuboid:
        raise RuntimeError("cuRobo could not import the fixture collision geometry")

    return world


def grasp_poses(env, positions, env_ids=None, quaternion=None):
    """Convert world-space TCP targets to hand goals; default to a downward grasp."""
    from curobo.types import DeviceCfg, Pose

    robot = env.scene["robot"]
    device = DeviceCfg(device=env.device)
    ids = slice(None) if env_ids is None else env_ids
    base = Pose(robot.data.root_pos_w[ids].contiguous(), robot.data.root_quat_w[ids].contiguous())
    quaternion = ([0.0, 1.0, 0.0, 0.0] if quaternion is None else quaternion)
    quaternion = device.to_device(quaternion).reshape(-1, 4).expand(len(positions), -1).contiguous()
    tcp = Pose(positions.contiguous(), quaternion)
    offset = env.cfg.scene.ee_frame.target_frames[0].offset
    hand_to_tcp = Pose.from_list([*offset.pos, *offset.rot], device)
    return base.inverse().multiply(tcp).multiply(hand_to_tcp.inverse())

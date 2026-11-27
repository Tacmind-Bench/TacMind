"""Shared robot motion planning and grasp verification helpers."""

from __future__ import annotations

from contextlib import contextmanager
import math

from benchmark.backends.gsmini.environment import PlanningFailed


ARM_LIMIT_MARGIN_RAD = 0.02


def _collision_cache_sizes(world, *cache_worlds):
    """Fit every planned world without launching collision lanes for spare slots."""
    worlds = (world, *cache_worlds)
    return {
        "mesh": max(len(scene.mesh) for scene in worlds),
        "cuboid": max(len(scene.cuboid) for scene in worlds),
    }


def _create_motion_planner(env, seed: int, world, *cache_worlds,
                           robot_config=None, velocity_scale: float = 1.0,
                           num_trajopt_seeds: int | None = None,
                           trajectory_knots: int | None = None):
    from curobo.motion_planner import MotionPlanner, MotionPlannerCfg
    from curobo.types import DeviceCfg
    if robot_config is None:
        from benchmark.backends.gsmini.sensors import planner_robot
        robot_config = planner_robot
    robot = robot_config(env)
    if velocity_scale != 1.0:
        robot["robot_cfg"]["kinematics"]["cspace"]["velocity_scale"] = velocity_scale

    options = {}
    if trajectory_knots is not None:
        from curobo.content import get_task_configs_path
        from curobo.config_io import load_yaml

        # cuRobo rounds each spline span to a control tick. Fewer knots let
        # short moves finish sooner without resampling or skipping validation.
        transition = load_yaml(str(get_task_configs_path() / "trajopt/transition_bspline_trajopt.yml"))
        transition["transition_model_cfg"]["n_knots"] = trajectory_knots
        options["trajopt_transition_model"] = transition

    planner = MotionPlanner(MotionPlannerCfg.create(
        robot=robot, scene_model=world,
        collision_cache=_collision_cache_sizes(world, *cache_worlds),
        device_cfg=DeviceCfg(device=env.device),
        interpolation_dt=env.step_dt,
        random_seed=seed, max_batch_size=1,
        num_trajopt_seeds=num_trajopt_seeds,
        **options,
    ))
    planner._collision_geometry_version = world._geometry_version
    return planner


@contextmanager
def collection_motion_planner(env, seed, world, *cache_worlds, session=None, **options):
    """Reuse a session planner or warm and close a planner for just this episode."""
    if session is not None:
        yield session.acquire_planner(env, seed, world, *cache_worlds, **options)
    else:
        with _create_motion_planner(env, seed, world, *cache_worlds, **options) as planner:
            planner.warmup(enable_graph=True, num_warmup_iterations=1)
            yield planner


def _planner_joint_state(robot, planner):
    """Snapshot measured joints in cuRobo's order without aliasing PhysX buffers."""
    from curobo.types import JointState

    robot_names = robot.joint_names
    names = list(planner.joint_names)
    indices = [robot_names.index(name) for name in names]
    return JointState.from_position(robot.data.joint_pos[..., indices], joint_names=names)


def _attach_payload_for_planning(
    env, planner, obstacle_names, read_collision_world,
    object_name: str, excluded_obstacle_names=(),
    include_table=True,
    object_path: str | None = None,
):
    """Attach measured scene geometry with cuRobo after physical grasp checks."""
    from curobo.sphere_fit import SphereFitType
    from curobo.types import DeviceCfg, Pose
    from benchmark.backends.gsmini.workspace import update_collision_world

    obstacles = tuple(name for name in obstacle_names
                      if name not in excluded_obstacle_names)
    world_objects = tuple(dict.fromkeys(
        (("Table",) if include_table else ()) + obstacles + (object_name,)))
    world = read_collision_world(env, world_objects)
    update_collision_world(planner, world)
    payload_path = object_path or f"/World/envs/env_0/{object_name}"
    payload = [item for item in world.objects
               if item.name == payload_path or item.name.startswith(payload_path + "/")]
    names = [item.name for item in payload]
    robot = env.scene["robot"]
    current = _planner_joint_state(robot, planner)
    pose_offset = Pose.from_list([0, 0, 0, 1, 0, 0, 0], DeviceCfg(device=env.device))
    collision_names = set(planner.scene_collision_checker.get_obstacle_names())
    manager = planner.attachment_manager
    manager.attach(
        current, payload, num_spheres=4, sphere_fit_type=SphereFitType.VOXEL,
        # cuRobo already transformed scene meshes into the robot frame.
        world_objects_pose_offset=pose_offset,
        disable_obstacle_names=[name for name in names if name in collision_names],
    )
    print(f"[CUROBO] attached payload collision: {names}", flush=True)


def _nearest_joint_solution(candidates, success, current, *, limits=None, joint_margin=0.0,
                            max_joint_jump=0.1):
    """Choose the successful IK solution nearest the current joints, rejecting branch jumps."""
    import torch

    delta = candidates - current[:, None, :]
    continuous = success.clone()
    if max_joint_jump is not None:
        continuous &= delta.abs().amax(dim=-1) <= max_joint_jump
    if limits is not None:
        clearance = torch.minimum(candidates - limits[:, None, :, 0],
                                  limits[:, None, :, 1] - candidates).amin(dim=-1)
        continuous &= clearance >= joint_margin
        best = clearance.masked_fill(~continuous, -torch.inf).amax(dim=-1, keepdim=True)
        continuous &= clearance >= best - 1e-6
    if not continuous.any(dim=-1).all():
        raise RuntimeError("Rejected an IK joint branch jump")
    distance = torch.linalg.vector_norm(delta, dim=-1).masked_fill(
        ~continuous, float("inf"))
    return candidates[torch.arange(current.shape[0], device=current.device),
                      distance.argmin(dim=-1)]


def _plan_nearest_branch(planner, goal, current):
    """Plan to a hand pose from the IK solution nearest the measured joints.

    cuRobo seeds trajectory optimization with arbitrary IK solutions, so the same hand
    pose can land on distant arm branches across seeds. Seeding from the nearest solution
    keeps the arm on its current branch while preserving pose goals and tool-pose criteria.
    """
    plan = None
    for attempt in range(5):  # cuRobo's default planning attempts.
        state = current.clone()
        ik = planner.ik_solver.solve_pose(goal, state, return_seeds=planner.ik_solver.config.num_seeds)
        success = ik.success.reshape(current.position.shape[0], -1)
        if not success.any(dim=-1).all():
            continue
        candidates = ik.solution.reshape(*success.shape, -1)
        nearest = _nearest_joint_solution(candidates, success, current.position, max_joint_jump=None)
        seeds = nearest[:, None].repeat(1, planner.trajopt_solver.config.num_seeds, 1)
        options = {}
        if attempt >= 1 and planner.graph_planner is not None:
            # Retain cuRobo's obstacle-routing fallback on the selected IK branch.
            trajectory = planner._get_graph_seed_trajectories(state, seeds)
            if trajectory is None:
                continue
            options.update(seed_traj=trajectory, finetune_attempts=3, finetune_dt_scale=0.75)
        plan = planner.trajopt_solver.solve_pose(
            goal, state, seed_config=seeds, use_implicit_goal=True, **options)
        if plan.success.any():
            break
    return plan


def _plan_pose(env, app, planner, action, hand_pose, label, *,
               allow_gripper_contact=False, repeat_factor=1,
               goal_for_duration=None, settle_seconds=None, interpolate_repeats=False):
    """Plan and replay a collision-aware hand pose through Isaac Lab actions."""
    import torch
    from curobo.types import GoalToolPose, Pose, ToolPoseCriteria
    from benchmark.backends.gsmini.execution import execute_trajectory

    robot = env.scene["robot"]
    current = _planner_joint_state(robot, planner)
    linear_insertion = label in ("insertion", "angled_insertion", "dynamic_insert",
                                 "vertical_insertion")
    if settle_seconds is None:
        settle_seconds = 1.0 if linear_insertion else env.motion_free_settle_s
    if linear_insertion:
        non_terminal_scale = 1.0 if label == "vertical_insertion" else 10.0
        if label == "angled_insertion":
            non_terminal_scale = env.insertion_path_scale
        # Goal-frame projection makes local z follow Task 0's tilted bore.
        criterion = ToolPoseCriteria.linear_motion(
            axis="z", non_terminal_scale=non_terminal_scale,
            project_distance_to_goal=label == "angled_insertion")
        planner.update_tool_pose_criteria({"panda_hand": criterion})
    contact_links = ()
    if allow_gripper_contact:
        contact_links = planner.kinematics.config.kinematics_config.grasp_contact_link_names or ()
        planner.disable_link_collision(contact_links)
    try:
        for _ in range(4 if goal_for_duration is not None else 1):
            goal = GoalToolPose.from_poses({"panda_hand": hand_pose})
            plan = _plan_nearest_branch(planner, goal, current)
            plan_succeeded = plan is not None and plan.success.all().item()
            if not plan_succeeded or goal_for_duration is None:
                break
            steps = int(plan.interpolated_last_tstep.max().item())
            arrival = goal_for_duration(
                steps * env.step_dt * repeat_factor + settle_seconds)
            displacement = torch.linalg.vector_norm(
                arrival.position - hand_pose.position, dim=-1).max().item()
            hand_pose = arrival
            if displacement <= 0.001:
                break
    finally:
        if allow_gripper_contact:
            planner.enable_link_collision(contact_links)
        if linear_insertion:
            planner.update_tool_pose_criteria({"panda_hand": ToolPoseCriteria()})
    if not plan_succeeded:
        status = "no plan" if plan is None else plan.success
        world_goal = Pose(robot.data.root_pos_w, robot.data.root_quat_w).multiply(hand_pose)
        current_tcp = env.scene["ee_frame"].data.target_pos_w[:, 0]
        try:
            ik = planner.ik_solver.solve_pose(goal, current)
            reachability = str(bool(ik.success.any().item()))
        except Exception as exc:
            reachability = f"check failed: {exc}"
        raise PlanningFailed(
            f"{label}: cuRobo found no collision-free arm path ({status}); "
            f"IK reachable={reachability}, current_tcp={current_tcp[0].tolist()}, "
            f"goal_hand_world={world_goal.position[0].tolist()}"
        )
    print(f"[PLAN] {label}", flush=True)
    execute_trajectory(env, app, plan, None, action, settle_seconds=settle_seconds,
                       repeat_factor=repeat_factor,
                       interpolate_repeats=interpolate_repeats,
                       tracking_wait_s=env.motion_tracking_wait_s,
                       max_tracking_error=(env.motion_insertion_tracking_tolerance_rad
                                           if linear_insertion else
                                           0.08 if label == "dynamic_source_grasp" else
                                           0.06 if label in ("dynamic_transfer",
                                                             "dynamic_transfer_correction")
                                           else env.motion_tracking_tolerance_rad))


def _move(env, app, planner, action, position, label, *, quaternion=None,
          allow_gripper_contact=False):
    from benchmark.backends.gsmini.workspace import grasp_poses

    hand_pose = grasp_poses(env, position, quaternion=quaternion)
    _plan_pose(env, app, planner, action, hand_pose, label,
               allow_gripper_contact=allow_gripper_contact)


def _rotation_pose(quaternion):
    """Create a cuRobo pose for quaternion-only operations."""
    import torch
    from curobo.types import Pose

    return Pose(torch.zeros_like(quaternion[..., :3]), quaternion)


def _tcp_object_pose(env):
    from curobo.types import Pose

    tcp = env.scene["ee_frame"].data
    obj = env.scene["object"].data
    return Pose(tcp.target_pos_w[:, 0], tcp.target_quat_w[:, 0]).inverse().multiply(
        Pose(obj.root_pos_w, obj.root_quat_w))


def _gripper_opening(env):
    robot = env.scene["robot"]
    fingers, _ = robot.find_joints(env.cfg.actions.gripper_action.joint_names)
    return (robot.data.joint_pos[:, fingers].sum(dim=-1)
            + env.cfg.grasp_width_offset)


def _gripper_at_open_target(robot, finger_ids, target):
    """Check that every finger is within 1 mm of its commanded open position."""
    error = (robot.data.joint_pos[:, finger_ids] - target).abs().max().item()
    if not math.isfinite(error):
        raise RuntimeError("Nonfinite gripper state during opening")
    return error <= 0.001


def _open_gripper(env, app, action, max_seconds=0.5, *, require_fully_open=True):
    """Open from the measured aperture over 0.5 seconds, then wait for two open samples."""
    import torch
    from benchmark.backends.gsmini.execution import step_env
    from benchmark.tasks.success import GoalNotReached

    robot = env.scene["robot"]
    ids, _ = robot.find_joints(env.cfg.actions.gripper_action.joint_names)
    gripper = env.action_manager.get_term("gripper_action")
    target = gripper._open_command
    start = (2 * ((robot.data.joint_pos[:, ids] - gripper._close_command)
                  / (target - gripper._close_command)) - 1).amax(dim=-1).clamp(-1., 1.)
    opened = torch.ones_like(start)
    release_steps = math.ceil(0.5 / env.step_dt)
    quiet = 0
    for step in range(release_steps + math.floor(max_seconds / env.step_dt)):
        action[:, -1] = torch.lerp(start, opened, min((step + 1) / release_steps, 1.0))
        step_env(env, app, action)
        at_target = _gripper_at_open_target(robot, ids, target)
        quiet = quiet + 1 if step >= release_steps and at_target else 0
        if quiet >= 2:
            return
    if require_fully_open:
        raise GoalNotReached("The gripper did not fully open before retreat")


def _verify_pose_stability(env, app, action, *, context: str,
                           max_position_drift: float = 0.005,
                           max_orientation_drift: float = 0.10,
                           max_wait_seconds: float,
                           pose_reader=None, advance=None) -> None:
    """Check a 0.5-second pose window using the caller's frame and step when supplied."""
    from curobo.types import Pose
    from benchmark.backends.gsmini.execution import step_env
    from benchmark.tasks.success import GoalNotReached, PoseStabilityWindow

    data = env.scene["object"].data
    if pose_reader is None:
        pose_reader = lambda: Pose(data.root_pos_w, data.root_quat_w)
    if advance is None:
        advance = lambda: step_env(env, app, action)

    window = PoseStabilityWindow(
        pose_reader(), step_dt=env.step_dt, max_position_drift=max_position_drift,
        max_orientation_drift=max_orientation_drift)
    limit = math.ceil(max_wait_seconds / env.step_dt)
    for _ in range(limit):
        advance()
        window.observe(pose_reader())
        if window.ready:
            print(f"[STABLE] {context}: {window.steps * env.step_dt:.2f}s, "
                  f"peak drift={window.peak_position_drift:.4f}m, "
                  f"{window.peak_orientation_drift:.3f}rad", flush=True)
            return
    raise GoalNotReached(f"{context} did not stabilize within {limit * env.step_dt:g}s")


def _check_grasp_motion(env):
    import torch
    from benchmark.tasks.success import GoalNotReached

    expected = env.grasp_reference
    actual = _tcp_object_pose(env)
    opening = _gripper_opening(env)
    center_local = env.grasp_center_local
    if center_local is None:
        position_error = torch.linalg.vector_norm(actual.position - expected.position, dim=-1)
    else:
        center_local = center_local.expand_as(expected.position)
        position_error = torch.linalg.vector_norm(
            actual.transform_points(center_local) - expected.transform_points(center_local),
            dim=-1,
        )
    angle_error = actual.angular_distance(expected)
    # Center tracking allows rolling payloads to rotate. Threaded payloads
    # must also retain their grasp orientation to transmit screw torque.
    orientation_required = center_local is None or env.require_grasp_orientation
    telemetry_valid = (torch.isfinite(torch.cat((actual.position, actual.quaternion), dim=-1)).all()
                       & torch.isfinite(opening).all() & torch.isfinite(angle_error).all())
    if not orientation_required:
        telemetry_valid &= (torch.linalg.vector_norm(actual.quaternion, dim=-1) > 0).all()
    if not telemetry_valid.item():
        raise RuntimeError("Grasp tracking received invalid pose or gripper telemetry")
    orientation_valid = (angle_error <= 0.35).all() if orientation_required else True
    valid = (position_error <= 0.02).all() & orientation_valid & (opening > 0.001).all()
    if not valid.item():
        robot = env.scene["robot"]
        finger_ids, _ = robot.find_joints(env.cfg.actions.gripper_action.joint_names)
        tcp_position = env.scene["ee_frame"].data.target_pos_w[0, 0]
        object_position = env.scene["object"].data.root_pos_w[0]
        raise GoalNotReached(
            "Grasp lost: object moved relative to the TCP "
            f"(position={position_error.max().item():.4f}m, "
            f"xyz={(actual.position - expected.position)[0].tolist()}, "
            f"angle={angle_error.max().item():.3f}rad, "
            f"sim_time={env.common_step_counter * env.step_dt:.2f}s, "
            f"tcp_world={tcp_position.tolist()}, object_world={object_position.tolist()}, "
            f"finger_q={robot.data.joint_pos[0, finger_ids].tolist()}, "
            f"opening={opening.max().item():.4f}m, "
            f"object_velocity={env.scene['object'].data.root_vel_w[0].tolist()})")


def _object_pose_hand_goal(env, desired, *, grasp=None):
    """Convert a desired grasped-object pose to cuRobo's panda_hand frame."""
    from benchmark.backends.gsmini.workspace import grasp_poses

    tcp_to_object = _tcp_object_pose(env) if grasp is None else grasp
    tcp_goal = desired.multiply(tcp_to_object.inverse())
    return grasp_poses(env, tcp_goal.position, quaternion=tcp_goal.quaternion)


def _move_object_pose(env, app, planner, action, desired, label, *, repeat_factor=1,
                      goal_for_duration=None, settle_seconds=None,
                      allow_gripper_contact=True):
    """Plan a hand pose that preserves the measured rigid grasp transform."""
    grasp = _tcp_object_pose(env)
    hand_goal = _object_pose_hand_goal(env, desired, grasp=grasp)
    hand_goal_for_duration = (
        None if goal_for_duration is None else
        lambda duration: _object_pose_hand_goal(env, goal_for_duration(duration), grasp=grasp)
    )
    _plan_pose(env, app, planner, action, hand_goal, label,
               allow_gripper_contact=allow_gripper_contact, repeat_factor=repeat_factor,
               goal_for_duration=hand_goal_for_duration,
               settle_seconds=settle_seconds)


def _make_pose_controller(env):
    """Create the shared absolute-pose DLS controller for local contact motions."""
    from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg

    controller = DifferentialIKController(
        DifferentialIKControllerCfg(command_type="pose", use_relative_mode=False, ik_method="dls"),
        num_envs=env.num_envs, device=env.device,
    )
    robot = env.scene["robot"]
    arm = env.action_manager.get_term("arm_action")
    joint_ids, _ = robot.find_joints(arm.cfg.joint_names, preserve_order=arm.cfg.preserve_order)
    hand_id = robot.find_bodies("panda_hand")[0][0]
    body_index = hand_id - 1 if robot.is_fixed_base else hand_id
    columns = joint_ids if robot.is_fixed_base else [index + 6 for index in joint_ids]
    controller.robot_binding = (robot, joint_ids, hand_id, body_index, columns)
    return controller


def _servo_hand_pose(env, app, controller, action, hand_goal, *, center_joints=False, max_joint_step=0.08,
                     joint_margin=ARM_LIMIT_MARGIN_RAD):
    """Execute one bounded local IK step using the live PhysX hand Jacobian."""
    from benchmark.backends.gsmini.execution import step_env

    arm = env.action_manager.get_term("arm_action")
    action[:, :arm.action_dim] = arm.position_actions(_hand_pose_joint_target(
        controller, hand_goal, center_joints=center_joints,
        max_joint_step=max_joint_step, joint_margin=joint_margin))
    step_env(env, app, action)


def _hand_pose_joint_target(controller, hand_goal, *, center_joints=False, max_joint_step=0.08,
                            joint_margin=ARM_LIMIT_MARGIN_RAD, centering_gain=0.05):
    """Return arm joint targets for one bounded local IK step using the live PhysX hand Jacobian."""
    import numpy as np
    import torch
    from curobo.types import Pose
    from isaaclab.utils.math import matrix_from_quat, quat_inv
    from scipy.optimize import lsq_linear

    robot, joint_ids, hand_id, body_index, columns = controller.robot_binding
    jacobian = robot.root_physx_view.get_jacobians()[:, body_index, :, columns].clone()
    rotation = matrix_from_quat(quat_inv(robot.data.root_quat_w))
    jacobian[:, :3] = rotation @ jacobian[:, :3]
    jacobian[:, 3:] = rotation @ jacobian[:, 3:]
    base = Pose(robot.data.root_pos_w, robot.data.root_quat_w)
    actual = base.inverse().multiply(Pose(
        robot.data.body_pos_w[:, hand_id], robot.data.body_quat_w[:, hand_id]))
    current = robot.data.joint_pos[:, joint_ids]
    controller.set_command(torch.cat((hand_goal.position, hand_goal.quaternion), dim=-1))
    delta = controller.compute(actual.position, actual.quaternion, jacobian, current) - current
    limits = robot.data.soft_joint_pos_limits[:, joint_ids]
    if center_joints:
        center = (limits.mean(dim=-1) - current).unsqueeze(-1)
        delta += centering_gain * (center - torch.linalg.pinv(jacobian) @ (jacobian @ center)).squeeze(-1)
    if not torch.isfinite(delta).all():
        raise RuntimeError("Local IK produced a non-finite joint command")
    delta *= max_joint_step / delta.abs().amax(dim=-1, keepdim=True).clamp_min(max_joint_step)
    lower = (limits[..., 0] + joint_margin - current).clamp_min(-max_joint_step)
    upper = (limits[..., 1] - joint_margin - current).clamp_max(max_joint_step)
    # A feasible proposed step already has zero residual. At an active bound,
    # redistribute its Cartesian motion over the other joints.
    constrained = ((delta < lower) | (delta > upper)).any(dim=-1)
    for i in constrained.nonzero().flatten().tolist():
        lo, hi = lower[i].double().cpu().numpy(), upper[i].double().cpu().numpy()
        if np.any(lo > hi):
            raise RuntimeError("Local IK cannot reach the joint margin within one control step")
        matrix = np.vstack((jacobian[i].cpu().numpy(), 0.01 * np.eye(len(joint_ids))))
        free = lo < hi
        step = lo.copy()
        if free.any():
            desired = matrix @ delta[i].cpu().numpy() - matrix[:, ~free] @ step[~free]
            result = lsq_linear(matrix[:, free], desired, bounds=(lo[free], hi[free]), method="bvls")
            if not result.success:
                raise RuntimeError(f"Bounded local IK failed: {result.message}")
            step[free] = result.x
        delta[i] = delta.new_tensor(step)
    return current + delta

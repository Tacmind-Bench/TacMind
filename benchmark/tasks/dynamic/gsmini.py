"""TacDynamic expert episode collection and motion policy."""

from __future__ import annotations

from collections import deque
from contextlib import ExitStack
from functools import partial
import math

from benchmark.scene.collision_geometry import bounds_corners
from benchmark.tasks.success import GoalNotReached, TaskSuccessMonitor, _dynamic_success, success_contract, verify_task_success
from benchmark.tasks.dynamic.scene import dynamic_goal_quaternion, dynamic_asset_scale, dynamic_payload_task, sample_dynamic_reset, _dynamic_obstacle_paths

HDMI_CENTER_TOLERANCE_M = 0.0005  # Demonstration target inside the 4 mm evaluation tolerance.


def _source_grasp_velocity(env, task):
    """Predict source motion along the carrier, without contact velocity jitter."""
    import torch

    velocity = torch.zeros_like(env.scene["object"].data.root_pos_w)
    if task["episode_config"]["profile"] == "platform_to_table":
        velocity[:, 1] = env.scene["platform"].data.root_vel_w[:, 1]
    return velocity


def _source_key_grasp_quaternion(source_quaternion):
    """Pinch the flat faces of a key that can rotate freely in its source lock."""
    from isaaclab.utils.math import quat_mul

    local = source_quaternion.new_tensor((0.0, 0.0, 1.0, 0.0))
    return quat_mul(source_quaternion, local.expand_as(source_quaternion))


def _source_pad_forces(env):
    import torch

    forces = torch.stack([env.scene[f"gsmini_{side}_contact"].data.force_matrix_w.sum(dim=(1, 2))
                          for side in ("left", "right")], dim=1).norm(dim=-1)
    if not torch.isfinite(forces).all():
        raise RuntimeError("Moving source closure has nonfinite target contact forces")
    return forces


def _close_moving_source_key(env, app, controller, action, goal):
    """Establish a bounded physical pinch before extracting the free key."""
    import torch
    from benchmark.contracts import gripper_action_metadata
    from benchmark.backends.gsmini.motion import _servo_hand_pose

    robot = env.scene["robot"]
    fingers, _ = robot.find_joints(env.cfg.actions.gripper_action.joint_names)
    mapping = gripper_action_metadata(env)
    opened = action.new_tensor(mapping["open"]).mean()
    closed = action.new_tensor(mapping["closed"]).mean()
    pending = robot.data.joint_pos[:, fingers].mean(dim=-1).clone()
    quiet = 0
    touched = False
    for _ in range(math.ceil(10.0 / env.step_dt)):
        measured = robot.data.joint_pos[:, fingers].mean(dim=-1)
        if not quiet:
            # Traverse the open gap faster, then retain the accepted contact
            # increments. Any measured contact latches the fine approach.
            airborne = not touched and (pending > closed + 0.006).all()
            # Once contact blocks finger travel, allow the small preload target
            # to advance without waiting for the fingers to pass through the key.
            increment, lead = (0.002, 0.003) if airborne else (0.00025, 0.001 if touched else 0.0005)
            floor = closed + 0.006 if airborne else closed
            candidate = (pending - increment).clamp_min(floor)
            pending = torch.where(measured - candidate <= lead, candidate, pending)
        action[:, -1] = (2 * (pending - closed) / (opened - closed) - 1).clamp(-1, 1)
        _servo_hand_pose(env, app, controller, action, goal())
        forces = _source_pad_forces(env)
        touched = touched or (forces > 0.0).any().item()
        preloaded = (pending <= closed).all() and (forces >= 0.1).all()
        quiet = quiet + 1 if preloaded else 0
        if quiet >= 3:
            return
    raise GoalNotReached(
        "Moving key did not establish stable bilateral contact within 10s: "
        f"forces={forces.tolist()}, target={pending.tolist()}, "
        f"measured={robot.data.joint_pos[:, fingers].mean(dim=-1).tolist()}")


def _conveyor_position(position, velocity_y, duration: float):
    # The conveyor constrains carrier motion to Y; X/Z velocity is contact jitter.
    future = position.clone()
    future[:, 1] += velocity_y * duration
    return future


def _future_fixture_pose(env, duration: float):
    from curobo.types import Pose

    target = env.scene["fixture"].data
    velocity_y = env.fixture_velocity_y
    if velocity_y is None:
        velocity_y = target.root_vel_w[:, 1]
    return Pose(_conveyor_position(target.root_pos_w, velocity_y, duration), target.root_quat_w)


def _key_turn_delta(start_yaw, end_yaw, wrist, limits):
    """Choose the equivalent yaw path with more available physical wrist travel."""
    import torch

    positive = torch.remainder(end_yaw - start_yaw, 2 * math.pi)
    negative = positive - 2 * math.pi
    # After alignment the downward hand's seventh axis opposes holder-local Z.
    def margin(delta):
        return torch.minimum(wrist - delta - limits[:, 0], limits[:, 1] - wrist + delta)
    return torch.where(margin(positive) >= margin(negative), positive, negative)


def _extract_moving_source_key(env, app, action, task, lift_distance):
    """Recenter and turn the real key through its lock before axial extraction."""
    import torch
    from curobo.types import Pose
    from isaaclab.utils.math import euler_xyz_from_quat, quat_from_euler_xyz, quat_slerp
    from benchmark.backends.gsmini.motion import _make_pose_controller, _object_pose_hand_goal, _servo_hand_pose, _tcp_object_pose

    obj, holder = env.scene['object'].data, env.scene['source_holder'].data
    controller = _make_pose_controller(env)

    def actual_local():
        return Pose(holder.root_pos_w, holder.root_quat_w).inverse().multiply(
            Pose(obj.root_pos_w, obj.root_quat_w))

    def move(end, phase):
        start = actual_local().clone()
        grasp = _tcp_object_pose(env).clone()
        distance = (end.position - start.position).norm(dim=-1).max().item()
        angle = start.angular_distance(end).max().item()
        turn_delta = None
        if phase == "turn_into_source_opening":
            robot = env.scene["robot"]
            wrist = robot.find_joints("panda_joint7")[0][0]
            joint = robot.data.joint_pos[:, wrist]
            limits = robot.data.soft_joint_pos_limits[:, wrist]
            _, _, start_yaw = euler_xyz_from_quat(start.quaternion)
            _, _, end_yaw = euler_xyz_from_quat(end.quaternion)
            turn_delta = _key_turn_delta(start_yaw, end_yaw, joint, limits)
            angle = turn_delta.abs().max().item()
        pace = (3.0 if phase in ("turn_into_source_opening", "axial_extract")
                else 2.0 if phase in ("recenter_x", "slide_to_opposite_outlet") else 1.0)
        increment = min(1.0, pace * 0.0005 / max(distance, 1e-12),
                        pace * 0.025 / max(angle, 1e-12))
        progress, quiet = 0.0, 0
        def interpolated(fraction):
            quaternion = (quat_from_euler_xyz(torch.zeros_like(start_yaw), torch.zeros_like(start_yaw),
                                             start_yaw + turn_delta * fraction) if turn_delta is not None
                          else torch.stack([quat_slerp(a, b.clone(), fraction)
                                            for a, b in zip(start.quaternion, end.quaternion)]))
            return Pose(torch.lerp(start.position, end.position, fraction), quaternion)

        for _ in range(math.ceil(8.0 / env.step_dt)):
            actual = actual_local()
            proposed = min(1.0, progress + increment)
            pending = interpolated(proposed)
            if ((pending.position - actual.position).norm(dim=-1).max() <= pace * 0.0015
                    and pending.angular_distance(actual).max() <= pace * 0.04):
                progress = proposed
            pending = interpolated(progress)
            # The original 0.1 s carrier feedforward plus half a held action frame.
            future = holder.root_pos_w.clone()
            future[:, 1] += env.scene['platform'].data.root_vel_w[:, 1] * (0.1 + env.step_dt / 2)
            desired = Pose(future, holder.root_quat_w).multiply(pending)
            # Retain the grasp frame while advancing the constrained path.
            # At its endpoint, correct measured pad slip instead of waiting
            # forever for the original rigid-grasp approximation to converge.
            hand_goal = (_object_pose_hand_goal(env, desired, grasp=grasp) if progress < 1.0
                         else _object_pose_hand_goal(env, desired))
            # Keep the measured pose lead above; brake before the rotation ends.
            turning = phase == 'turn_into_source_opening' and progress < 0.85
            _servo_hand_pose(env, app, controller, action, hand_goal,
                             center_joints=True, max_joint_step=0.16 if turning else 0.08)
            actual = actual_local()
            error = (actual.position - end.position).norm(dim=-1).max().item()
            angle_error = actual.angular_distance(end).max().item()
            # Lateral contact can rock the key in the long slot. Once centered,
            # the next phase straightens it in the round bore; forcing the old
            # tilt here loads the slot walls until the key slips out of the pads.
            angle_tolerance = 0.06 if phase == "recenter_x" else 0.004
            quiet = quiet + 1 if progress == 1.0 and error <= 0.00035 and angle_error <= angle_tolerance else 0
            if quiet >= 3:
                return
        raise GoalNotReached(f'Moving key {phase} did not physically converge within 8s: '
                           f'position_error={error:.6f}m, angle_error={angle_error:.5f}rad')

    initial = actual_local().clone()
    nominal = initial.position.new_tensor([task['episode_config']['source_payload_offset_m']])
    # Full-mesh source sweep: clear the chamber roofs, keeping the measured tilt.
    seated = initial.clone()
    seated.position[:, 2] = 0.117693868
    move(seated, 'lower_in_chamber')
    centered = seated.clone()
    centered.position[:, 0] = nominal[:, 0]
    move(centered, 'recenter_x')
    _, _, yaw = euler_xyz_from_quat(initial.quaternion)
    upright = centered.clone()
    upright.position[:, 1] = nominal[:, 1]
    upright.quaternion = quat_from_euler_xyz(torch.zeros_like(yaw), torch.zeros_like(yaw), yaw)
    move(upright, 'align_in_round_bore')
    aligned = upright.clone()
    # The equivalent opposite outlet avoids exhausting the real wrist's lower limit.
    aligned.quaternion = initial.quaternion.new_tensor([[0.0, 0.0, 0.0, -1.0]])
    move(aligned, 'turn_into_source_opening')
    aligned.position[:, 0] = 0.011885566
    move(aligned, 'slide_to_opposite_outlet')
    extracted = aligned.clone()
    extracted.position[:, 2] = initial.position[:, 2] + lift_distance
    move(extracted, 'axial_extract')


def _fixture_local_goal(target, task: dict, local_position):
    from curobo.types import Pose

    return Pose(target.root_pos_w.new_tensor([local_position]),
                target.root_quat_w.new_tensor([dynamic_goal_quaternion(task)]))


def _dynamic_fixture_pose(env, task: dict, local_position, duration: float):
    local = _fixture_local_goal(env.scene["fixture"].data, task, local_position)
    return _future_fixture_pose(env, duration).multiply(local)


def _dynamic_goal(env, task: dict, duration: float = 0.0):
    return _dynamic_fixture_pose(
        env, task, task["episode_config"]["goal_offset_in_fixture_m"], duration,
    )


def _bore_axes(fixture, episode):
    from benchmark.backends.gsmini.motion import _rotation_pose

    axis = fixture.root_pos_w.new_tensor(episode["bore_axis_local"])
    axis /= axis.norm().clamp_min(1e-8)
    return axis, _rotation_pose(fixture.root_quat_w).transform_points(axis.expand_as(fixture.root_pos_w))


def _attach_dynamic_payload(env, planner, obstacles):
    from benchmark.backends.gsmini.motion import _attach_payload_for_planning
    from benchmark.tasks.dynamic.episode import read_dynamic_world

    _attach_payload_for_planning(env, planner, obstacles, partial(read_dynamic_world, obstacles=obstacles),
                                 "object", excluded_obstacle_names=("object",), object_path=obstacles["object"])


def _realign_slipped_hdmi(env, app, controller, action, task, goal, paths, planner):
    """Clear the socket axially before rotating the physically held plug."""
    from curobo.types import Pose
    from benchmark.backends.gsmini.motion import _move_object_pose, _object_pose_hand_goal, _servo_hand_pose, _tcp_object_pose
    from benchmark.tasks.dynamic.episode import dynamic_motion_planner

    plug = env.scene["object"].data
    cfg = task["episode_config"]
    _, axis = _bore_axes(env.scene["fixture"].data, cfg)
    clearance = cfg["target_fixture_wall_height_m"] + cfg["insert_segment_length_m"]
    start, attitude, grasp = plug.root_pos_w.clone(), plug.root_quat_w.clone(), _tcp_object_pose(env)
    travel = max(0.0, clearance - ((start - goal.position) * axis).sum().item())
    steps = max(1, math.ceil(travel / (0.015 * env.step_dt)))
    for index in range(1, steps + round(0.5 / env.step_dt) + 1):
        desired = Pose(start + axis * travel * min(index / steps, 1.0), attitude)
        _servo_hand_pose(env, app, controller, action, _object_pose_hand_goal(env, desired, grasp=grasp),
                         max_joint_step=0.035)
    if not (_source_pad_forces(env) > 0).all() or ((plug.root_pos_w - start) * axis).sum() < travel / 2:
        raise GoalNotReached("The HDMI plug did not withdraw with both finger pads in contact")

    obstacles = _dynamic_obstacle_paths(paths)
    with ExitStack() as resources:
        if planner is None:
            planner = resources.enter_context(dynamic_motion_planner(
                env, env.cfg.seed, obstacles, velocity_scale=2 ** -0.5, trajectory_knots=8))
        else:
            planner.attachment_manager.detach()  # The slip changed the grasp transform.
        _attach_dynamic_payload(env, planner, obstacles)
        hover = Pose(goal.position + axis * clearance, goal.quaternion)
        _move_object_pose(env, app, planner, action, hover, "realign_above_socket", settle_seconds=0.15)


def _center_held_hdmi(env, app, controller, action, task, monitor, *, paths, planner=None):
    """Close the residual pose error of a held plug at the stationary socket."""
    from curobo.types import Pose
    from benchmark.backends.gsmini.motion import ARM_LIMIT_MARGIN_RAD, _object_pose_hand_goal, _servo_hand_pose

    goal = _dynamic_goal(env, task)
    plug = env.scene["object"].data
    step = 0.02 * env.step_dt
    remaining = math.ceil(2.0 / env.step_dt)
    realigned = False
    status = monitor.update()
    while remaining:
        contact = _source_pad_forces(env) > 0
        aligned = status["axis_alignment"] >= task["episode_config"]["success_axis_alignment"]
        if not contact.all() or not aligned:
            if realigned or not contact.any():
                raise GoalNotReached("The HDMI plug did not retain its grasp and alignment at re-entry")
            _realign_slipped_hdmi(env, app, controller, action, task, goal, paths, planner)
            # Re-entry also traverses the clearance above the socket.
            realigned = True
            remaining = math.ceil(3.0 / env.step_dt)
            status = monitor.update()
            continue
        delta = goal.position - plug.root_pos_w
        desired = Pose(plug.root_pos_w + delta * (step / delta.norm().clamp_min(step)), goal.quaternion)
        _servo_hand_pose(env, app, controller, action, _object_pose_hand_goal(env, desired),
                         max_joint_step=0.04, center_joints=realigned,
                         joint_margin=ARM_LIMIT_MARGIN_RAD * (2 if realigned else 1))
        status = monitor.update()
        if (status["success"] and status["radial_error_m"] <= HDMI_CENTER_TOLERANCE_M
                and (_source_pad_forces(env) > 0).all()):
            return status
        remaining -= 1
    raise GoalNotReached(f"HDMI did not reach the socket centre: {status}")


def _track_seated_power_plug(env, app, action, task, monitor):
    """Keep the plug centred as the outlet moves through the scoring window."""
    from benchmark.backends.gsmini.motion import _make_pose_controller, _object_pose_hand_goal, _servo_hand_pose

    controller = _make_pose_controller(env)
    for _ in range(math.ceil(2.0 / env.step_dt)):
        # Holding the last world-space command lets the outlet slide away.
        goal = _dynamic_goal(env, task, env.step_dt)
        _servo_hand_pose(env, app, controller, action, _object_pose_hand_goal(env, goal))
        status = monitor.update()
        if status["success"]:
            return status
    raise GoalNotReached(f"Power plug did not settle in the moving outlet: {status}")


def _dynamic_entry(env, task: dict, duration: float = 0.0, clearance: float = 0.0):
    local_position = list(task["episode_config"]["target_entry_local_m"])
    local_position[2] += clearance
    return _dynamic_fixture_pose(env, task, local_position, duration)


def _dynamic_approach(env, task: dict, duration: float = 0.0):
    """Return the GSmini approach in the moving fixture's local frame."""
    episode = task["episode_config"]
    clearance = float(episode["carry_clearance_m"])
    if task["task_id"] == 0:
        return _dynamic_entry(env, task, duration, clearance)
    axis = episode["bore_axis_local"]
    length = math.sqrt(sum(value * value for value in axis))
    position = [value + clearance * axis[index] / length
                for index, value in enumerate(episode["goal_offset_in_fixture_m"])]
    if episode.get("prealign_insert_bias"):
        position = [value + bias for value, bias in zip(position, episode["insert_command_bias_m"], strict=True)]
    return _dynamic_fixture_pose(env, task, position, duration)


def _wait_for_dynamic_target(env, app, planner, action, task, max_seconds=30.0):
    """Wait physically for an in-hand target to enter the arm's IK workspace."""
    from curobo.types import GoalToolPose
    from benchmark.backends.gsmini.motion import _object_pose_hand_goal, _planner_joint_state
    from benchmark.backends.gsmini.execution import hold
    from benchmark.backends.gsmini.environment import PlanningFailed

    interval = max(1, round(0.25 / env.step_dt)) * env.step_dt
    checks = math.ceil(max_seconds / interval)
    robot = env.scene["robot"]
    for index in range(checks + 1):
        current = _planner_joint_state(robot, planner)
        hand = _object_pose_hand_goal(env, _dynamic_approach(env, task))
        result = planner.ik_solver.solve_pose(
            GoalToolPose.from_poses({"panda_hand": hand}), current,
        )
        if bool(result.success.any().item()):
            if index:
                print(f"[WAIT] Moving target entered IK workspace after "
                      f"{index * interval:.2f}s", flush=True)
            return
        if index < checks:
            hold(env, app, action, interval)
    raise PlanningFailed(f"Moving target did not enter IK workspace within {max_seconds:g}s")


def _insertion_fractions(env, task, goal, bore_world, travel, segment_length):
    """Coalesce airborne waypoints; keep the original waypoints near contact."""
    import torch
    from curobo.types import Pose
    from benchmark.backends.gsmini.geometry import _asset_geometry

    episode = task["episode_config"]
    fixture = env.scene["fixture"].data
    projections = []
    for role, position, quaternion in (("fixture", fixture.root_pos_w, fixture.root_quat_w),
                                       ("object", goal.position, goal.quaternion)):
        asset_type = episode["fixture_asset_type" if role == "fixture" else "payload_asset_type"]
        low, high = _asset_geometry(asset_type)
        corners = torch.tensor(bounds_corners((low, high)), device=env.device,
                               dtype=position.dtype)
        corners *= torch.tensor(dynamic_asset_scale(task, role), device=env.device)
        pose = Pose(position - goal.position, quaternion)
        world = pose.batch_transform_points(corners[None].expand(position.shape[0], -1, -1).contiguous())
        projections.append((world * bore_world[:, None]).sum(dim=-1))
    # Bounding boxes are conservative: the tip stays 5 mm above the whole fixture.
    contact_travel = (projections[0].amax(dim=-1) - projections[1].amin(dim=-1)).clamp_min(0)
    contact_travel = contact_travel.max().item() + 0.005
    segments = max(1, math.ceil(travel / segment_length))
    first = max(1, math.floor(max(0.0, travel - contact_travel) / travel * segments)) if travel else 1
    # Keep moving-target updates frequent; static key and gear fixtures use longer spans.
    airborne_step = (0.04 if episode["object_family"] in ("key", "gear")
                     and episode["profile"] == "platform_to_table" else 0.02)
    stride = max(1, math.floor(airborne_step / segment_length))
    return [index / segments for index in (*range(stride, first, stride),
                                           *range(first, segments + 1))]


def _execute_insertion_fractions(fractions, travel, segment_length, move):
    """Split an unplannable airborne move before any physics steps execute."""
    from benchmark.backends.gsmini.environment import PlanningFailed

    pending = deque(fractions)
    previous = 0.0
    while pending:
        fraction = pending.popleft()
        try:
            move(fraction)
        except PlanningFailed:
            if (fraction - previous) * travel <= segment_length * (1 + 1e-6):
                raise
            midpoint = (previous + fraction) / 2
            pending.extendleft((fraction, midpoint))
            print(f"[INSERT_PLAN] Splitting airborne move at progress={midpoint:.3f}", flush=True)
        else:
            previous = fraction


def _bulb_support_errors(actual, supported):
    import torch
    from benchmark.backends.gsmini.motion import _rotation_pose

    axis = torch.zeros_like(actual.position)
    axis[:, 2] = 1.0
    actual_axis = _rotation_pose(actual.quaternion).transform_points(axis)
    supported_axis = _rotation_pose(supported.quaternion).transform_points(axis)
    tilt = torch.acos((actual_axis * supported_axis).sum(dim=-1).clamp(-1.0, 1.0))
    drift = torch.linalg.vector_norm((actual.position - supported.position)[:, :2], dim=-1)
    return drift.max().item(), tilt.max().item()


def _regrasp_threaded_bulb(env, app, action, future_goal, rewind_angle, *, suite, close_command,
                          tilt_limit, radial_limit, lift_speed, rewind_speed,
                          max_joint_step, joint_margin, gripper_speed, axial_floor=-0.002,
                          use_wrist_travel=False, rewind_max_joint_step=None):
    """Open beyond the bulb diameter, rewind while tracking the socket and regrasp."""
    from curobo.types import Pose
    from benchmark.backends.gsmini.geometry import _asset_geometry
    from benchmark.backends.gsmini.motion import _make_pose_controller, _rotation_pose, _servo_hand_pose, _tcp_object_pose, _verify_pose_stability
    from benchmark.expert.tabletop import _geometric_grasp_position, _threaded_object_quaternion
    from benchmark.backends.gsmini.workspace import grasp_poses
    from benchmark.tasks.success import PoseStabilityWindow

    data = env.scene["object"].data
    reference = future_goal(0.0)
    supported = reference.inverse().multiply(Pose(data.root_pos_w.clone(), data.root_quat_w.clone()))
    tcp = env.scene["ee_frame"].data
    local_tcp = reference.inverse().multiply(Pose(tcp.target_pos_w[:, 0].clone(),
                                                 tcp.target_quat_w[:, 0].clone()))
    controller = _make_pose_controller(env)
    stability = PoseStabilityWindow(supported, step_dt=env.step_dt,
                                    max_position_drift=0.001, max_orientation_drift=0.02)

    def supported_pose():
        return future_goal(0.0).inverse().multiply(Pose(data.root_pos_w, data.root_quat_w))

    def track(angle, *, follow_body=False, follow_axis=False, lift=0.0, joint_step=None):
        if follow_body:
            local_tcp.position = supported_pose().position + _rotation_pose(
                supported.quaternion).transform_points(grasp_point)
        goal = future_goal(0.2)
        quaternion = _rotation_pose(_threaded_object_quaternion(
            local_tcp.quaternion.new_tensor([[1.0, 0.0, 0.0, 0.0]]), angle)).multiply(
                _rotation_pose(local_tcp.quaternion)).quaternion
        position = local_tcp.position.clone()
        if follow_axis:
            actual_body = supported_pose()
            position = actual_body.transform_points(grasp_point)
            quaternion = _rotation_pose(actual_body.quaternion).multiply(
                _rotation_pose(supported.quaternion).inverse()).multiply(
                    _rotation_pose(quaternion)).quaternion
        position[:, 2] += lift
        desired = goal.multiply(Pose(position, quaternion))
        _servo_hand_pose(env, app, controller, action,
                         grasp_poses(env, desired.position, quaternion=desired.quaternion),
                         max_joint_step=max_joint_step if joint_step is None else joint_step,
                         joint_margin=joint_margin)
        actual = supported_pose()
        drift, tilt = _bulb_support_errors(actual, supported)
        drift = max(drift, actual.position[:, :2].norm(dim=-1).max().item())
        relative = supported.inverse().multiply(actual).quaternion[0]
        twist = 2 * math.atan2(abs(relative[3].item()), abs(relative[0].item()))
        height = actual.position[:, 2].min().item()
        lift = (actual.position[:, 2] - supported.position[:, 2]).max().item()
        if not all(math.isfinite(value) for value in (drift, tilt, twist, height)):
            raise RuntimeError("Non-finite bulb support state during regrasp")
        if (drift > radial_limit or tilt > tilt_limit or twist > 0.25
                or height < axial_floor or lift > 0.003):
            raise GoalNotReached(f"Bulb lost socket support during regrasp: radial={drift:.4f}m, axial={height:.4f}m, "
                               f"tilt={tilt:.3f}rad, twist={twist:.3f}rad, rewind={angle:.3f}rad")
        stability.observe(actual)
        return desired

    robot = env.scene["robot"]
    _verify_pose_stability(
        env, app, action, context="Thread support before opening",
        max_position_drift=0.001, max_orientation_drift=0.02, max_wait_seconds=3.0,
        pose_reader=supported_pose, advance=lambda: track(0.0))
    supported = supported_pose().clone()
    tcp = env.scene["ee_frame"].data
    local_tcp = future_goal(0.0).inverse().multiply(Pose(
        tcp.target_pos_w[:, 0].clone(), tcp.target_quat_w[:, 0].clone()))
    grasp_point = Pose(data.root_pos_w, data.root_quat_w).inverse().transform_points(
        _geometric_grasp_position(env, env.task, suite=suite))
    _, maximum = _asset_geometry("tactile_bulb")
    clearance = max(0.02, float(maximum[2]) + 0.02 - grasp_point[:, 2].min().item())
    env.grasp_reference = None
    finger_ids, _ = robot.find_joints(env.cfg.actions.gripper_action.joint_names)
    open_target = env.action_manager.get_term("gripper_action")._open_command
    initial_command = action[:, -1].clone()
    opening_seconds = (1.0 - initial_command).abs().max().item() / gripper_speed
    opening_steps = max(1, math.ceil(opening_seconds / env.step_dt))
    for index in range(1, opening_steps + 1):
        action[:, -1] = initial_command + (1.0 - initial_command) * index / opening_steps
        track(0.0)
    action[:, -1] = 1.0
    for _ in range(25):
        if (robot.data.joint_pos[:, finger_ids] - open_target).abs().max().item() < 0.001:
            break
        track(0.0)
    else:
        raise RuntimeError("Bulb gripper did not fully open before regrasp movement")
    clearance_steps = max(1, math.ceil(clearance / (lift_speed * env.step_dt)))
    for index in range(1, clearance_steps + 1):
        track(0.0, follow_body=True, lift=clearance * index / clearance_steps)
    for _ in range(25):
        desired = track(0.0, follow_body=True, lift=clearance)
        actual_z = env.scene["ee_frame"].data.target_pos_w[:, 0, 2]
        if (actual_z >= desired.position[:, 2] - 0.001).all():
            break
    else:
        raise RuntimeError("Bulb gripper did not reach clearance before wrist rewind")
    if use_wrist_travel:
        # Regrasp at a new azimuth on the round bulb to use the remaining wrist
        # travel. Keep a margin to its existing limit and the clearance checks.
        wrist, = robot.find_joints("panda_joint7")[0]
        available = (robot.data.joint_pos[:, wrist]
                     - robot.data.soft_joint_pos_limits[:, wrist, 0] - 0.3).min().item()
        rewind_angle += max(0.0, min(0.8, available - rewind_angle))
    rewind_steps = math.ceil(abs(rewind_angle) / (rewind_speed * env.step_dt))
    # The larger target lead is confined to the open gripper above the bulb.
    for index in range(1, rewind_steps + 1):
        track(rewind_angle * index / rewind_steps, follow_axis=True, lift=clearance,
              joint_step=rewind_max_joint_step)
    for _ in range(25):
        desired = track(rewind_angle, follow_axis=True, lift=clearance,
                        joint_step=rewind_max_joint_step)
        tcp = env.scene["ee_frame"].data
        actual = Pose(tcp.target_pos_w[:, 0], tcp.target_quat_w[:, 0])
        if actual.angular_distance(desired).max().item() < 0.02:
            break
    else:
        raise RuntimeError(f"Bulb regrasp wrist did not finish rewinding before closure: "
                           f"angle={actual.angular_distance(desired).max().item():.4f}rad, "
                           f"joints={env.scene['robot'].data.joint_pos.tolist()}")
    for index in range(1, clearance_steps + 1):
        track(rewind_angle, follow_axis=True, lift=clearance * (1 - index / clearance_steps))
    for _ in range(25):
        desired = track(rewind_angle, follow_axis=True)
        tcp = env.scene["ee_frame"].data
        actual = Pose(tcp.target_pos_w[:, 0], tcp.target_quat_w[:, 0])
        center = future_goal(0.0).transform_points(supported_pose().transform_points(grasp_point))
        error = (actual.position - center).norm(dim=-1).max().item()
        if error < 0.001 and actual.angular_distance(desired).max().item() < 0.02:
            break
    else:
        raise RuntimeError(f"Bulb regrasp did not reach the grasp center before closure: {error:.4f}m")
    closing_seconds = abs(close_command - 1.0) / gripper_speed
    pressure_steps = max(1, math.ceil(closing_seconds / env.step_dt))
    for index in range(1, pressure_steps + 1):
        action[:, -1] = 1.0 + (close_command - 1.0) * index / pressure_steps
        track(rewind_angle, follow_axis=True)
    # Hold the closed grasp in the socket frame instead of chasing contact deflection.
    tcp = env.scene["ee_frame"].data
    local_tcp = future_goal(0.0).inverse().multiply(Pose(
        tcp.target_pos_w[:, 0].clone(), tcp.target_quat_w[:, 0].clone()))
    if not stability.ready:
        _verify_pose_stability(
            env, app, action, context="Thread grasp after closing",
            max_position_drift=0.001, max_orientation_drift=0.02, max_wait_seconds=3.0,
            pose_reader=supported_pose, advance=lambda: track(0.0))
    env.grasp_reference = _tcp_object_pose(env)
    print("[THREAD] physical regrasp complete", flush=True)


def run(app, seed: int, output, task_id: int, *, session=None) -> None:
    from pathlib import Path
    import torch
    from curobo.types import Pose
    from isaaclab.envs import ManagerBasedRLEnv
    from benchmark.catalog import get_task
    from benchmark.backends.gsmini.motion import _check_grasp_motion, _make_pose_controller, _move, _move_object_pose, _plan_pose, _tcp_object_pose
    from benchmark.backends.gsmini.environment import GSminiRuntimeMixin, initialize_task_environment, _hold_current_arm_action
    from benchmark.backends.gsmini.recording import _prepare_recording_step, _start_episode

    from benchmark.expert.tabletop import _execute_threaded_insertion, _geometric_grasp_position
    from benchmark.tasks.dynamic.episode import (
        DynamicRuntimeMixin, dynamic_motion_planner, dynamic_planner_options, make_dynamic_environment_config,
        prepare_dynamic_episode, read_dynamic_world,
    )
    from benchmark.tasks.dynamic.scene import _seating_metrics
    from benchmark.backends.gsmini.execution import hold
    from benchmark.backends.gsmini.workspace import grasp_poses, update_collision_world

    task = get_task("tac_dynamic", task_id)
    episode = task["episode_config"]
    success_goal = success_contract(task, suite="tac_dynamic")["goal"]
    reset = sample_dynamic_reset(task, seed)
    reused = session is not None and session.env is not None
    if reused:
        paths = session.env.dynamic_reset_context[2]
    else:
        _, paths, cfg = make_dynamic_environment_config(app, task, reset, seed)
    in_hand = bool(episode["in_hand_reset"])
    threaded_insertion = in_hand and episode["object_family"] == "bulb"
    synthetic_task = dynamic_payload_task(task)
    obstacle_paths = _dynamic_obstacle_paths(paths)

    class RecordingEnv(DynamicRuntimeMixin, GSminiRuntimeMixin, ManagerBasedRLEnv):
        episode = None
        episode_start_step = None
        expert_success_monitor = None

        def step(self, action):
            if self.episode is not None:
                elapsed = (self.common_step_counter - self.episode_start_step) * self.step_dt
                if elapsed >= float(episode["episode_timeout_s"]):
                    raise GoalNotReached(
                        f"TacDynamic {task_id} exceeded its {episode['episode_timeout_s']}s timeout"
                    )
            _prepare_recording_step(self, action)
            result = super().step(action)
            terminated, truncated = result[2], result[3]
            if (terminated | truncated).any():
                manager = self.termination_manager
                fired = [name for name, value in zip(
                    manager.active_terms, manager._term_dones[0].tolist(),
                ) if value]
                position = self.scene["object"].data.root_pos_w[0].tolist()
                raise RuntimeError(
                    f"TacDynamic {task_id} environment terminated; terms={fired}, "
                    f"object_position={position}, timeout={truncated.tolist()}"
                )
            if self.grasp_reference is not None:
                _check_grasp_motion(self)
            if self.expert_success_monitor is not None and threaded_insertion:
                self.expert_success_monitor.update()
            return result

    with ExitStack() as resources:
        if reused:
            env = session.env
            session.reset(seed)
        else:
            env = RecordingEnv(cfg=cfg, dynamic_task=task)
            env.require_grasp_orientation = threaded_insertion
            env.task = synthetic_task
            lifetime = session.resources if session is not None else resources
            initialize_task_environment(lifetime, env, seed, task=task)
            lifetime.callback(env.sim.stop)
            if session is not None:
                from benchmark.tasks.dynamic.scene import bind_dynamic_reset
                bind_dynamic_reset(env, task, reset, paths)
                session.env = env
        def bind_grasp_reference():
            object_data = env.scene["object"].data
            object_pose = Pose(object_data.root_pos_w, object_data.root_quat_w)
            tcp_position = env.scene["ee_frame"].data.target_pos_w[:, 0]
            env.grasp_center_local = object_pose.inverse().transform_points(tcp_position)
            env.grasp_reference = _tcp_object_pose(env)

        action = prepare_dynamic_episode(
            env, app, task, synthetic_task, reset, paths, after_grasp=bind_grasp_reference)
        if threaded_insertion:
            env.expert_success_monitor = TaskSuccessMonitor(env, task, suite="tac_dynamic")
        expected_speed = reset["belt_speed_mps"]

        previous_planner = session.planner if session is not None else None
        planner = resources.enter_context(dynamic_motion_planner(
            env, seed, obstacle_paths, session=session,
            **dynamic_planner_options(task_id)))

        def update_world(*excluded):
            names = (name for name in obstacle_paths if name not in excluded)
            update_collision_world(planner, read_dynamic_world(env, names, obstacles=obstacle_paths))

        if session is not None:
            print(f"[SESSION] environment_reused={reused}, "
                  f"planner_reused={planner is previous_planner}", flush=True)
        if in_hand:
            _wait_for_dynamic_target(env, app, planner, action, task)
        reset_metadata = {"belt_speed_mps": expected_speed, "reset": reset}
        if env.settled_platform_mount is not None:
            reset_metadata["platform_mount"] = env.settled_platform_mount
        _start_episode(resources, env, Path(output), "tac_dynamic", seed, task=task,
                       extra_env_args=reset_metadata)
        env.episode_start_step = env.common_step_counter

        if not in_hand:
            source = env.scene["object"].data
            grasp_position = _geometric_grasp_position(env, synthetic_task, suite="tac_dynamic")
            grasp_offset = float(episode["grasp_offset_m"])
            grasp_xy_offset = tuple(map(float, episode["grasp_xy_offset_m"]))
            if grasp_offset or any(grasp_xy_offset):
                local_offset = torch.tensor([[*grasp_xy_offset, 0.0]],
                                            device=env.device,
                                            dtype=source.root_pos_w.dtype).expand_as(
                                                source.root_pos_w)
                local_offset = local_offset * torch.tensor(
                    dynamic_asset_scale(task, "object"), device=env.device,
                    dtype=source.root_pos_w.dtype,
                )
                local_offset[:, 2] += grasp_offset
                grasp_position = Pose(source.root_pos_w, source.root_quat_w).transform_points(
                    local_offset) + (grasp_position - source.root_pos_w)
            grasp_quaternion = episode["source_grasp_quaternion_wxyz"]
            measured_key_attitude = task_id == 6
            if measured_key_attitude:
                grasp_quaternion = _source_key_grasp_quaternion(source.root_quat_w.clone())
            grasp_local = Pose(source.root_pos_w, source.root_quat_w).inverse().transform_points(
                grasp_position)
            velocity = _source_grasp_velocity(env, task)

            def grasp_target(clearance, duration):
                point = grasp_position + velocity * duration
                point[:, 2] += clearance
                return grasp_poses(env, point, quaternion=grasp_quaternion)

            update_world("object")
            approach_target = partial(grasp_target, float(episode["transport_clearance_m"]))
            _plan_pose(env, app, planner, action, approach_target(0.0), "dynamic_source_approach",
                       goal_for_duration=approach_target, settle_seconds=0.2,
                       repeat_factor=int(episode["source_approach_repeat_factor"]))
            grasp_position = Pose(source.root_pos_w, source.root_quat_w).transform_points(
                grasp_local)
            if measured_key_attitude:
                # Refresh after the unloaded approach, then retain this attitude
                # throughout descent and closure rather than chasing contact rocking.
                grasp_quaternion = _source_key_grasp_quaternion(source.root_quat_w.clone())
            velocity = _source_grasp_velocity(env, task)
            grasp_goal = grasp_poses(env, grasp_position, quaternion=grasp_quaternion)
            update_world("object")
            _plan_pose(env, app, planner, action, grasp_goal, "dynamic_source_grasp",
                       allow_gripper_contact=True, goal_for_duration=partial(grasp_target, 0.0),
                       settle_seconds=float(episode["source_grasp_settle_seconds"]))
            action[:, -1] = -1.0
            if episode["profile"] == "platform_to_table":
                from benchmark.backends.gsmini.motion import _servo_hand_pose
                close_controller = _make_pose_controller(env)
                def close_goal():
                    position = Pose(source.root_pos_w, source.root_quat_w).transform_points(grasp_local)
                    position += _source_grasp_velocity(env, task) * 0.1
                    return grasp_poses(env, position, quaternion=grasp_quaternion)

                if task_id == 6:
                    _close_moving_source_key(env, app, close_controller, action, close_goal)
                elif task_id == 8:
                    # The housing can press on the source socket before either pad holds the plug.
                    contacts = 0
                    for _ in range(math.ceil(2.0 / env.step_dt)):
                        _servo_hand_pose(env, app, close_controller, action, close_goal())
                        contacts = contacts + 1 if (_source_pad_forces(env) > 0).all() else 0
                        if contacts == 2:
                            break
                    else:
                        raise GoalNotReached("HDMI pickup did not establish contact on both pads")
                else:
                    for _ in range(math.ceil(0.25 / env.step_dt)):
                        _servo_hand_pose(env, app, close_controller, action, close_goal())
            else:
                hold(env, app, action, 0.25)
            bind_grasp_reference()
            source_z = source.root_pos_w[:, 2].clone()
            lift_distance = float(episode["grasp_lock_lift_m"])
            if task_id == 4:
                seating = _seating_metrics(env.sim.stage, paths, scene=env.scene)
                # A nominal 5 cm lift barely reaches the source rim. Reserve
                # clearance for measured tracking error before tilting in transit.
                lift_distance = max(lift_distance, seating['insertion_depth_m'] + 0.01)
            if task_id == 6:
                _extract_moving_source_key(env, app, action, task, lift_distance)
            else:
                lift_velocity_y = _source_grasp_velocity(env, task)[:, 1]
                lift_segment = episode["source_lift_segment_length_m"]
                lift_segments = (1 if lift_segment is None else
                                 max(1, math.ceil(lift_distance / float(lift_segment))))
                for index in range(1, lift_segments + 1):
                    segment_goal = source.root_pos_w.clone()
                    segment_goal[:, 2] = source_z + lift_distance * index / lift_segments

                    def lift_goal(duration):
                        position = _conveyor_position(segment_goal, lift_velocity_y, duration)
                        return Pose(position, source.root_quat_w.clone())

                    _move_object_pose(env, app, planner, action,
                                      Pose(segment_goal, source.root_quat_w.clone()),
                                      "dynamic_grasp_lift", goal_for_duration=lift_goal,
                                      settle_seconds=0.05)
            if task_id in (4, 6):
                seating = _seating_metrics(env.sim.stage, paths, scene=env.scene)
                if seating['insertion_depth_m'] > -0.003:
                    raise RuntimeError(f'Payload did not fully clear its source holder: {seating}')
            lift_height = (source.root_pos_w[:, 2] - source_z).item()
            minimum_lift = float(episode["minimum_source_lift_m"])
            if lift_height < minimum_lift:
                raise RuntimeError(
                    f"Payload did not physically lift from source: {lift_height:.4f}m "
                    f"(required {minimum_lift:.4f}m)"
                )
            if task_id == 5 and not (_source_pad_forces(env) > 0.01).all():
                raise GoalNotReached("Table key lifted without contact on both gel pads")

        target = env.scene["fixture"].data
        _attach_dynamic_payload(env, planner, obstacle_paths)
        goal_offset = episode["goal_offset_in_fixture_m"]
        goal_local = _fixture_local_goal(target, task, goal_offset)

        def future_goal(duration):
            return _future_fixture_pose(env, duration).multiply(goal_local)

        bore_local, bore_world = _bore_axes(target, episode)
        vertical_entry = task_id == 0
        approach_goal = partial(_dynamic_approach, env, task)
        transfer_tolerance = float(episode["transfer_approach_tolerance_m"])
        corrections = int(episode["transfer_correction_attempts"])
        approach = approach_goal(0.0)
        for attempt in range(1 + max(0, corrections)):
            label = "dynamic_transfer" if attempt == 0 else "dynamic_transfer_correction"
            _move_object_pose(env, app, planner, action, approach, label, allow_gripper_contact=False,
                              goal_for_duration=approach_goal, settle_seconds=float(episode["transfer_settle_seconds"]),
                              repeat_factor=int(episode["transfer_repeat_factor"]))
            approach = approach_goal(0.0)
            transfer_error = torch.linalg.vector_norm(
                env.scene["object"].data.root_pos_w - approach.position, dim=-1,
            ).max().item()
            if transfer_error <= transfer_tolerance:
                break
        if transfer_error > transfer_tolerance:
            raise RuntimeError(
                f"Dynamic transfer missed its approach pose by {transfer_error:.4f}m: "
                f"object={env.scene['object'].data.root_pos_w[0].tolist()}, "
                f"approach={approach.position[0].tolist()}, "
                f"fixture={target.root_pos_w[0].tolist()}, "
                f"fixture_velocity={target.root_vel_w[0, :3].tolist()}"
            )
        if vertical_entry:
            entry_goal = _dynamic_entry(env, task)
            _move_object_pose(
                env, app, planner, action, entry_goal, "dynamic_entry_align",
                goal_for_duration=lambda duration: _dynamic_entry(env, task, duration),
                settle_seconds=0.05,
            )

        update_world("object", "fixture")
        start = env.scene["object"].data.root_pos_w
        start_relative = start - target.root_pos_w
        goal_now = future_goal(0.0)
        if threaded_insertion:
            goal_now.position += bore_world * float(episode["thread_engagement_range_m"][1])
        displacement = torch.dot((goal_now.position - start)[0], bore_world[0])
        travel = abs(displacement.item())
        insert_overshoot = float(episode["insert_overshoot_m"])
        insert_settle = float(episode["insert_settle_seconds"])
        insert_repeat = int(episode["insert_repeat_factor"])
        travel += insert_overshoot
        segment_length = float(episode["insert_segment_length_m"])
        insertion_label = "vertical_insertion" if vertical_entry else "dynamic_insert"
        correction_limit = float(episode["insert_xy_correction_limit_m"])
        radial_tolerance = float(episode["success_radial_tolerance_m"])
        if threaded_insertion:
            fractions = [1.0]
        elif task_id not in (2, 10) and (in_hand or task_id == 6 or not episode["coalesce_airborne_insertions"]):
            # The stationary key lock allows longer spans, with the same subdivision on planning failure.
            spacing = 0.02 if task_id == 6 else segment_length
            segments = max(1, math.ceil(travel / spacing))
            fractions = [index / segments for index in range(1, segments + 1)]
        else:
            fractions = _insertion_fractions(
                env, task, Pose(goal_now.position - bore_world * insert_overshoot,
                                goal_now.quaternion), bore_world, travel, segment_length)
        # The stationary angled tube bore needs continuous contact motion;
        # repeated short plans can rock the tube and unload its pinch.
        local_insert = task_id in (2, 4, 8)
        insert_local = goal_local
        if local_insert:
            from benchmark.backends.gsmini.motion import _object_pose_hand_goal, _servo_hand_pose
            insert_controller = _make_pose_controller(env)
            insert_offset = [value + bias for value, bias in
                             zip(goal_offset, episode["insert_command_bias_m"], strict=True)]
            insert_local = _fixture_local_goal(target, task, insert_offset)
        previous_fraction = 0.0
        local_insert_done = False

        def insert_fraction(fraction):
            nonlocal previous_fraction, local_insert_done
            if local_insert_done:
                return
            def insert_goal(duration, fraction=fraction):
                fixture = _future_fixture_pose(env, duration)
                final = fixture.multiply(insert_local)
                if threaded_insertion:
                    final.position += bore_world * float(episode["thread_engagement_range_m"][1])
                # Interpolate relative to the predicted fixture so the payload follows the conveyor.
                goal_relative = final.position - bore_world * insert_overshoot - fixture.position
                position = fixture.position + start_relative + (goal_relative - start_relative) * fraction
                return Pose(position, final.quaternion)

            if local_insert:
                distance = (fraction - previous_fraction) * travel
                # Keep contact motion slower than coalesced airborne spans.
                speed = ((0.04 if task_id == 8 else 0.02)
                         if distance > segment_length * (1 + 1e-6)
                         else 0.01 if task_id == 4 else 0.005)
                steps = max(1, math.ceil(distance / (speed * env.step_dt)))
                advance_steps = steps
                if task_id == 2 and fraction == 1.0:
                    steps += math.ceil(5.0 / env.step_dt)
                quiet = 0
                for index in range(1, steps + 1):
                    current_fraction = previous_fraction + (fraction - previous_fraction) * min(index / advance_steps, 1.0)
                    if task_id == 2:
                        position = env.scene["object"].data.root_pos_w
                        relative = Pose(target.root_pos_w, target.root_quat_w).inverse().transform_points(position)
                        height = relative[0, 2].item()
                        lag = ((position - insert_goal(0.0, current_fraction).position) * bore_world).sum().item()
                        if (lag > 0.001 and height
                                < episode["goal_offset_in_fixture_m"][2] + 0.006):
                            action[:, -1] = float(episode["transport_preload_command"])
                    desired = insert_goal(0.2, current_fraction)
                    _servo_hand_pose(env, app, insert_controller, action,
                                     _object_pose_hand_goal(env, desired))
                    quiet = quiet + 1 if _dynamic_success(env, success_goal)["success"] else 0
                    if quiet >= int(episode["success_stable_steps"]):
                        if task_id in (4, 8):
                            _hold_current_arm_action(env, action)
                        local_insert_done = True
                        break
                previous_fraction = fraction
            else:
                _move_object_pose(env, app, planner, action, insert_goal(0.0),
                                  insertion_label, repeat_factor=insert_repeat,
                                  goal_for_duration=insert_goal,
                                  settle_seconds=insert_settle)

        _execute_insertion_fractions(fractions, travel, segment_length, insert_fraction)

        if threaded_insertion:
            final = future_goal(0.0)
            engage = Pose(
                final.position + bore_world * float(episode["thread_engagement_range_m"][1]),
                final.quaternion,
            )
            def threaded_success():
                return env.expert_success_monitor.update()["success"]
            _execute_threaded_insertion(
                env, app, planner, action, engage, final.position, final.quaternion,
                # Anticipate the measured actuator lag while the socket moves.
                goal_for_duration=future_goal, tracking_horizon=0.2,
                angular_speed=2.5,
                follow_grasp_translation=False,
                grasp_axial_correction=0.0015,
                engaged_angular_speed=1.5, engaged_max_joint_step=0.3,
                regrasp=lambda angle: _regrasp_threaded_bulb(env, app, action, future_goal, angle,
                    suite="tac_dynamic",
                    close_command=float(episode["in_hand_reset"]["preclose_command"]),
                    lift_speed=0.3, rewind_speed=3.5, max_joint_step=0.3,
                    joint_margin=0.05, gripper_speed=10.0,
                    use_wrist_travel=True,
                    axial_floor=float(episode["success_axial_range_m"][0]),
                    tilt_limit=math.acos(float(episode["success_axis_alignment"])),
                    radial_limit=float(episode["success_radial_tolerance_m"])),
                success_check=threaded_success,
            )

        def correct_insertion():
            _move_object_pose(
                env, app, planner, action, future_goal(0.0), "vertical_insertion",
                repeat_factor=insert_repeat, goal_for_duration=future_goal,
                settle_seconds=0.0,
            )

        if vertical_entry and not _dynamic_success(env, success_goal)["success"]:
            correct_insertion()

        if correction_limit:
            object_pose = Pose(env.scene["object"].data.root_pos_w,
                               env.scene["object"].data.root_quat_w)
            fixture_pose = Pose(target.root_pos_w, target.root_quat_w)
            relative = fixture_pose.inverse().multiply(object_pose)
            error = relative.position[0] - goal_local.position[0]
            axial_error = torch.dot(error, bore_local)
            radial_error = error - axial_error * bore_local
            radial_distance = torch.linalg.vector_norm(radial_error).item()
            if radial_tolerance < radial_distance <= correction_limit:
                corrected_relative = Pose(relative.position - radial_error,
                                          relative.quaternion)

                def corrected_goal(duration):
                    return _future_fixture_pose(env, duration).multiply(corrected_relative)

                _move_object_pose(env, app, planner, action, corrected_goal(0.0),
                                  "dynamic_realign",
                                  goal_for_duration=corrected_goal,
                                  settle_seconds=0.1)
                hold(env, app, action, 0.2)

        if in_hand and not threaded_insertion:
            # Short trajectories can stop above a contacted moving socket.
            # Recompute the grasp transform and target from measured PhysX
            # poses, instead of accepting the commanded endpoint as insertion.
            for _ in range(int(episode["max_fine_align"])):
                if _dynamic_success(env, success_goal)["success"]:
                    break
                correct_insertion()

        stable_steps = int(episode["success_stable_steps"])
        if episode["release_after_insert"]:
            env.grasp_reference = None
            action[:, -1] = 1.0
            hold(env, app, action, 0.2)
            update_world()
            planner.attachment_manager.detach()
            retreat = env.scene["ee_frame"].data.target_pos_w[:, 0].clone()
            retreat[:, 2] += 0.08
            _move(env, app, planner, action, retreat, "dynamic_retreat",
                  allow_gripper_contact=True)
        elif not vertical_entry:
            hold(env, app, action, stable_steps * env.step_dt)

        if not threaded_insertion:
            env.expert_success_monitor = TaskSuccessMonitor(env, task, suite="tac_dynamic")
        if vertical_entry and not episode["release_after_insert"]:
            result = _track_seated_power_plug(env, app, action, task, env.expert_success_monitor)
        elif task_id == 8:
            result = _center_held_hdmi(env, app, insert_controller, action, task, env.expert_success_monitor,
                                       paths=paths, planner=planner)
        else:
            result = verify_task_success(env, app, action, task, suite="tac_dynamic")
        print(f"[SUCCESS] TacDynamic {task_id}; belt={expected_speed:.4f}m/s, "
              f"radial={result['radial_error_m']:.4f}m, "
              f"axial={result['axial_error_m']:.4f}m, "
              f"axis={result['axis_alignment']:.3f}; saved {output}", flush=True)

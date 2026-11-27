"""Shared tabletop expert strategies for Precision, Recog and Extra."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager, nullcontext
from functools import partial
from pathlib import Path

from benchmark.tasks.success import (
    GoalNotReached, TaskSuccessMonitor, _task_object_goal, _insertion_errors,
    minimum_retrieval_distance, verify_task_success,
)
from benchmark.backends.gsmini.environment import GSminiCollectionSession, GSminiRuntimeMixin, _hold_current_arm_action, initialize_task_environment, _make_env_cfg
from benchmark.backends.gsmini.geometry import _asset_geometry
from benchmark.backends.gsmini.episode import prepare_tabletop_episode
from benchmark.backends.gsmini.motion import (
    _attach_payload_for_planning, _check_grasp_motion, _gripper_opening, _make_pose_controller,
    _move, _move_object_pose, _nearest_joint_solution, _object_pose_hand_goal, _open_gripper,
    _planner_joint_state, _rotation_pose, _tcp_object_pose, _verify_pose_stability,
    collection_motion_planner,
)
from benchmark.backends.gsmini.recording import _prepare_recording_step, _start_episode


def _peg_gripper_command(command, force, target_force, vertical_speed):
    """Reduce pinch pressure to allow gravity rotation; catch excessive slip."""
    import math

    if not all(math.isfinite(value) for value in (command, force, target_force, vertical_speed)):
        raise RuntimeError("Peg force control received non-finite telemetry")
    delta = -0.02 if vertical_speed < -0.005 else max(-0.005, min(0.005, (force - target_force) * 0.01))
    return max(-1.0, min(1.0, command + delta))


def _reorient_peg(env, app, action):
    """Hold the hand fixed while the peg swings under gravity, then lock it."""
    import math
    import torch
    from curobo.types import Pose
    from benchmark.backends.gsmini.execution import step_env

    obj = env.scene["object"].data
    point = env.peg_grasp_point_local
    tcp = env.scene["ee_frame"].data.target_pos_w[:, 0].clone()
    finger_ids, _ = env.scene["robot"].find_joints(env.cfg.actions.gripper_action.joint_names)
    command = env.scene["robot"].data.joint_pos[:, finger_ids].mean().item() / 0.02 - 1.0
    env.grasp_reference = None
    quiet = 0
    previous = None
    previous_pivot = None

    def pinch_forces():
        return [sum(env.scene[name].data.force_matrix_w.norm(dim=-1).sum().item()
                    for name in (f"gsmini_{side}_contact", f"gsmini_{side}_case_contact"))
                for side in ("left", "right")]

    for index in range(math.ceil(12.0 / env.step_dt)):
        pose = Pose(obj.root_pos_w, obj.root_quat_w)
        pivot = pose.transform_points(point)
        gap = torch.linalg.vector_norm(pivot - tcp).max().item()
        if not math.isfinite(gap) or gap > 0.025:
            raise RuntimeError(f"Peg escaped the controlled pinch: pivot drift={gap:.4f}m")
        forces = pinch_forces()
        # Low normal force permits a gravity-driven swing without changing friction.
        # Root descent is part of the intended swing. Detect slip at the pinch
        # point so gravity rotation is not mistaken for a falling grasp.
        pivot_speed = (0.0 if previous_pivot is None else
                       (pivot[0, 2] - previous_pivot[0, 2]).item() / env.step_dt)
        previous_pivot = pivot.clone()
        command = _peg_gripper_command(command, sum(forces) / 2, 0.04, pivot_speed)
        action[:, -1] = command
        step_env(env, app, action)
        axis = _rotation_pose(obj.root_quat_w).transform_points(
            torch.tensor([[0.0, 0.0, 1.0]], device=env.device))[0]
        aligned = axis[2].item() > 0.99
        stationary = previous is not None and torch.linalg.vector_norm(axis - previous).item() < 0.01
        quiet = quiet + 1 if aligned and stationary else 0
        previous = axis.clone()
        if index % 20 == 0:
            print(f"[REORIENT] axis_z={axis[2].item():.3f}, force={forces}, command={command:.4f}", flush=True)
        if quiet >= math.ceil(0.1 / env.step_dt):
            # Build a holding pinch without squeezing the soft pads fully shut.
            lock_steps = math.ceil(0.5 / env.step_dt)
            for _ in range(lock_steps):
                command = _peg_gripper_command(command, sum(pinch_forces()) / 2, 2.0, 0.0)
                action[:, -1] = command
                step_env(env, app, action)
            locked_axis = _rotation_pose(obj.root_quat_w).transform_points(
                torch.tensor([[0.0, 0.0, 1.0]], device=env.device))[0]
            if locked_axis[2].item() < 0.99:
                raise RuntimeError("Peg lost vertical alignment while locking the pinch")
            env.grasp_reference = _tcp_object_pose(env)
            return
    raise RuntimeError("Peg did not become vertical under gravity within 12s")


def _grasp_horizontal_peg(env, app, planner, action, center, quaternion):
    """Approach above the box, then servo short contact motions with physical drives."""
    import math
    import torch
    from benchmark.backends.gsmini.motion import _servo_hand_pose
    from benchmark.backends.gsmini.execution import hold
    from benchmark.backends.gsmini.workspace import grasp_poses

    above = center.clone()
    above[:, 2] += 0.16
    _move(env, app, planner, action, above, "box_approach", quaternion=quaternion)
    controller = _make_pose_controller(env)

    def track(destination):
        start = env.scene["ee_frame"].data.target_pos_w[:, 0].clone()
        steps = max(1, math.ceil(torch.linalg.vector_norm(destination - start).max().item() / 0.005))
        for index in range(1, steps + 1):
            point = start + (destination - start) * index / steps
            _servo_hand_pose(env, app, controller, action, grasp_poses(env, point, quaternion=quaternion))
        hold(env, app, action, 0.3)
        error = torch.linalg.vector_norm(env.scene["ee_frame"].data.target_pos_w[:, 0] - destination).max().item()
        if error > 0.005:
            raise RuntimeError(f"Box grasp servo blocked by physical contact: TCP error={error:.4f}m")

    track(center)
    action[:, -1] = -1.0
    hold(env, app, action, 0.5)
    env.grasp_reference = _tcp_object_pose(env)
    lift = env.scene["ee_frame"].data.target_pos_w[:, 0].clone()
    lift[:, 2] += 0.16
    track(lift)


def _sorting_slots(points, seed):
    from benchmark.tasks.recog.gsmini import _search_order

    slots = sorted(points, key=lambda name: tuple(round(v, 3) for v in points[name]))
    return slots, _search_order(len(slots), seed)


def _verify_sorting_housing_clearance(env):
    """Reject housing contact at any of the preceding physics substeps."""
    import math
    import torch

    sensors = [env.scene[f"gsmini_{side}_case_contact"].data for side in ("left", "right")]
    forces = torch.cat([history.reshape(-1, 3) for data in sensors
                        for history in (data.net_forces_w_history, data.force_matrix_w_history)])
    peak = forces.norm(dim=-1).max().item()
    if not math.isfinite(peak):
        raise RuntimeError("Ball sorting received non-finite GSmini housing contact forces")
    if peak > 0.0:
        raise GoalNotReached(f"Ball sorting touched a GSmini housing ({peak:.3f} N)")


def _search_sorting_ball(resources, env, app, planner, action, task, seed, *, suite):
    """Probe randomized physical slots, retaining rejected grasps in the episode."""
    import torch
    from curobo.types import Pose
    from benchmark.backends.gsmini.motion import _servo_hand_pose
    from benchmark.catalog import candidate_names as _candidate_names
    from benchmark.backends.gsmini.geometry import _object_center_local
    from benchmark.tasks.recog.gsmini import _candidate_binding, _configure_search_recording, _grasp_with_contact, _release_search_candidate, _search_until_match, _verify_candidate_contact
    from benchmark.backends.gsmini.execution import hold
    from benchmark.backends.gsmini.workspace import grasp_poses, read_collision_world, update_collision_world

    names = _candidate_names(task)
    target = task["obj_of_interest"][0]
    points = {}
    for name in task["tactile_targets"]:
        with _candidate_binding(env, name, target):
            points[name] = _geometric_grasp_position(env, dict(task, obj_of_interest=[name]), suite=suite)[0, :2].tolist()
    slots, order = _sorting_slots(points, seed)
    attempts = ExitStack()
    resources.callback(attempts.close)
    candidate_forces = _configure_search_recording(env, names, slots)

    def probe(slot):
        name = slots[slot]
        attempts.enter_context(_candidate_binding(env, name, target))
        candidate_task = dict(task, obj_of_interest=[name])
        env.search_slot, env.search_phase, env.search_match = slot, 0, -1
        action[:, -1] = 1.0
        update_collision_world(planner, read_collision_world(env, ("Table", *(n for n in task["objects"] if n != name))))
        center = _geometric_grasp_position(env, candidate_task, suite=suite)
        overhead = center.clone()
        overhead[:, 2] += 0.10
        _move(env, app, planner, action, overhead, "search_approach")
        env.search_phase = 1
        probe_forces = partial(candidate_forces, slot)
        # Limit each finger's commanded change to 0.5 mm per control step.
        _grasp_with_contact(env, app, action, candidate_task,
                            contact_forces=probe_forces,
                            max_close_command_step=0.025, min_force_n=0.01)
        # Same post-contact metadata teacher as the blind expert, not a tactile classifier.
        matched = name == target
        env.search_match, env.search_phase = int(matched), 3 if matched else 2
        hold(env, app, action, 0.5)
        _verify_candidate_contact(probe_forces())
        print(f"[SEARCH] slot={slot}, bilateral contact, match={matched}", flush=True)
        return matched

    release = partial(_release_search_candidate, env, app, planner, action, attempts)

    selected = _search_until_match(order, probe, release)
    lift_forces = partial(candidate_forces, selected)
    lift_preload_n = 3.0
    lift_close_step = 0.005
    # The same light probe is used for both balls. Increase the preload only
    # after recognition so the gel pads can carry the golf ball during the lift.
    _grasp_with_contact(env, app, action, task,
                        contact_forces=lift_forces, max_close_command_step=lift_close_step,
                        min_force_n=lift_preload_n)
    env.grasp_center_local = _object_center_local(env, task)[None]
    env.grasp_reference = _tcp_object_pose(env)
    ball = env.scene["object"].data

    def ball_center():
        return Pose(ball.root_pos_w, ball.root_quat_w).transform_points(env.grasp_center_local)

    source_center = ball_center()
    tcp = env.scene["ee_frame"].data
    start = tcp.target_pos_w[:, 0].clone()
    lift = start.clone()
    lift[:, 2] += 0.14
    controller = _make_pose_controller(env)
    quaternion = tcp.target_quat_w[0, 0].tolist()
    for index in range(1, 71):
        point = start + (lift - start) * index / 70
        # Follow rolling on the pads while retaining the vertical lift target.
        point[:, :2] += (ball_center() - source_center)[:, :2]
        normal_loads = lift_forces().norm(dim=-1)
        if not torch.isfinite(normal_loads).all():
            raise RuntimeError("Ball sorting received non-finite gel contact forces during lift")
        correction = (normal_loads.min() - lift_preload_n).clamp(-1.0, 1.0) * lift_close_step
        action[:, -1] = (action[:, -1] + correction).clamp(-1.0, 1.0)
        _servo_hand_pose(env, app, controller, action, grasp_poses(env, point, quaternion=quaternion))
    return source_center[:, 2].clone()


def _planner_velocity_scale(expert_family: str) -> float:
    if expert_family in ("tactile_search", "tactile_insertion"):
        return 0.5
    return 1.0


def _configure_bulb_gripper(cfg, task):
    object_name = task["obj_of_interest"][0]
    if task["objects"][object_name]["type"] != "tactile_bulb":
        return
    command = {"panda_finger_joint.*": float(task["reset_contract"]["gripper_joint_pos"])}
    cfg.actions.gripper_action.close_command_expr = command.copy()


def _retreat_collision_objects(obstacles, target_name: str, object_name: str):
    """Include all fixtures and the released object in the retract plan."""
    return ("Table", *dict.fromkeys((*obstacles, target_name, object_name)))


def _align_above_bore(track, measure, *, max_corrections: int, radial_clearance) -> None:
    """Close small bore-entry residuals with measured IK corrections."""
    for correction in range(max_corrections + 1):
        radial, axial, angle = measure()
        if radial <= radial_clearance and axial <= 0.0005 and angle <= 0.002:
            return
        if correction == max_corrections:
            raise RuntimeError(
                "Bulb cannot align within the measured bore clearance: "
                f"radial={radial:.5f}m, axial={axial:.5f}m, angle={angle:.3f}rad"
            )
        print(f"[THREAD] precision bore correction {correction + 1}: "
              f"radial={radial:.5f}m, axial={axial:.5f}m, angle={angle:.3f}rad",
              flush=True)
        track()


@contextmanager
def _precise_bore_planning(planner):
    """Use the same native IK and trajectory endpoint precision for narrow bores."""
    configs = (planner.ik_solver.config, planner.trajopt_solver.config)
    previous = [(config.position_tolerance, config.orientation_tolerance) for config in configs]
    for config in configs:
        config.position_tolerance = 0.0001
        config.orientation_tolerance = 0.001
    try:
        yield
    finally:
        for config, tolerances in zip(configs, previous):
            config.position_tolerance, config.orientation_tolerance = tolerances


def _bore_staging_pose(env, goal, object_goal, target_name):
    """Measure the existing inclined-bore staging goal in world coordinates."""
    import torch
    from curobo.types import Pose

    target = env.scene[target_name].data
    entry_local = torch.tensor([goal["insertion_entry_local"]],
                               device=env.device, dtype=object_goal.position.dtype)
    entry = Pose(target.root_pos_w, target.root_quat_w).transform_points(entry_local)
    axis_local = torch.zeros_like(object_goal.quaternion[..., :3])
    axis_local[..., 2] = 1.0
    axis = _rotation_pose(object_goal.quaternion).transform_points(axis_local)
    return Pose(entry + 0.05 * axis, object_goal.quaternion), axis


def _geometric_grasp_position(env, task: dict, *, suite: str):
    """Aim at an authored grasp point or the asset's physical bounds center."""
    import torch
    from curobo.types import Pose

    name = task["obj_of_interest"][0]
    spec = task["objects"][name]
    family = task["episode_config"]["expert_family"] if suite != "tac_dynamic" else None
    contract = task.get("reset_contract")
    if contract and contract["mode"] in ("in_hand", "box_bottom"):
        grasp_point = contract["grasp_point_local"]
    else:
        minimum, maximum = _asset_geometry(spec["type"])
        grasp_point = [(minimum[axis] + maximum[axis]) * 0.5 for axis in range(3)]
        if spec["type"] == "test_tube_insert" and family == "tube":
            # Leave the 130 mm tube's top clear of the GSmini palm (52 mm above TCP).
            grasp_point[2] = 0.085
    center = torch.tensor(grasp_point, device=env.device,
                          dtype=env.scene["object"].data.root_pos_w.dtype)
    center *= torch.tensor(spec["scale"], device=env.device, dtype=center.dtype)
    if family == "tactile_reorientation":
        # Leave only 7 mm above the pinch so the swinging tip clears the sensor case.
        center[2] = 0.099 * spec["scale"][2]
        center[1] += 0.006
        env.peg_grasp_point_local = center[None].clone()
    elif family == "tactile_search":
        # Pinch the upper body with the sensor case clear of the box floor.
        center[2] += 0.010
    elif (spec["type"] == "gear_large"
          or (spec["type"] == "gear_medium"
              and suite == "tac_extra")):
        # Pinch the upper rim symmetrically; an off-center circular pinch ejects the gear.
        center[2] += 0.025
    elif spec["type"] == "key_insert":
        # Pinch the exposed head; the blade center lies inside the source lock.
        center[:] = 0.0
    elif spec["type"] == "hdmi_connector":
        # Pinch the upper body with clearance from the tabletop around its base.
        center[2] += 0.008
    obj = env.scene["object"].data
    return Pose(obj.root_pos_w, obj.root_quat_w).transform_points(center.expand_as(obj.root_pos_w))


def _threaded_object_quaternion(initial_quaternion, yaw_rad: float):
    """Rotate the grasped object around its local insertion axis."""
    from curobo.types import Pose

    euler = initial_quaternion.new_zeros((*initial_quaternion.shape[:-1], 3))
    euler[..., 2] = yaw_rad
    return _rotation_pose(initial_quaternion).multiply(Pose.from_euler_xyz(euler)).quaternion


def _thread_progress_height(planned, measured, advance):
    """Preserve the 2 mm pitch without lifting the bulb after it settles deeper."""
    import math

    return max(0.0, min(planned - max(0.0, advance) * 0.002 / (2 * math.pi), measured))


def _unwrap_thread_angle(measured, reference):
    import math

    return reference + math.atan2(math.sin(measured - reference), math.cos(measured - reference))


def _thread_rotation_command(observed, end, lead, bias):
    """Correct bounded angular lag using the measured screw phase."""
    if observed <= end + lead:
        bias = max(-0.25, min(0.0, bias + 0.2 * (end - observed)))
    return max(end, observed - lead) + bias, bias


def _thread_grasp(env, *, follow_translation=True, axial_correction_limit=0.0):
    """Track the pinch point while preserving the captured torque reference."""
    grasp = env.grasp_reference.clone()
    if follow_translation:
        grasp.position = -_rotation_pose(grasp.quaternion).transform_points(
            _tcp_object_pose(env).inverse().position)
    elif axial_correction_limit:
        # Correct only bounded axial pad slip; retain lateral and torque references.
        point = grasp.inverse().position
        measured = _tcp_object_pose(env).inverse().position
        point[:, 2] += (measured[:, 2] - point[:, 2]).clamp(
            -axial_correction_limit, axial_correction_limit)
        grasp.position = -_rotation_pose(grasp.quaternion).transform_points(point)
    return grasp


def _execute_threaded_insertion(env, app, planner, action, engage_pose,
                                target_position, initial_quaternion,
                                *, angular_speed, goal_for_duration,
                                tracking_horizon, regrasp, success_check,
                                engaged_angular_speed, engaged_max_joint_step,
                                initial_max_joint_step=0.2,
                                follow_grasp_translation=True, rotation_lead_limit=0.3,
                                grasp_axial_correction=0.0):
    """Center above the bore, then follow the screw path with bounded local IK."""
    import math
    import torch
    from curobo.types import GoalToolPose, Pose
    from benchmark.backends.gsmini.execution import step_env

    yaw = -(4 * 2 * math.pi + 2.0)
    pitch = 0.002
    start = Pose(env.scene["object"].data.root_pos_w.clone(),
                 env.scene["object"].data.root_quat_w.clone())
    env.grasp_reference = _tcp_object_pose(env)
    world_to_goal = Pose(target_position, initial_quaternion).inverse()
    engage_relative = world_to_goal.multiply(engage_pose)
    approach_relative = world_to_goal.multiply(start)
    approach_delta = engage_relative.position - approach_relative.position

    def current_engage(duration=0.0):
        return goal_for_duration(duration).multiply(engage_relative)
    robot = env.scene["robot"]
    arm = env.action_manager.get_term("arm_action")
    arm_ids, arm_names = robot.find_joints(arm.cfg.joint_names,
                                           preserve_order=arm.cfg.preserve_order)
    planner_ids = [robot.joint_names.index(name) for name in planner.joint_names]
    arm_columns = (slice(None) if planner.joint_names == arm_names else
                   [planner.joint_names.index(name) for name in arm_names])
    local_axis = start.position.new_tensor([[0.0, 0.0, 1.0]])
    contact_links = planner.kinematics.config.kinematics_config.grasp_contact_link_names or ()
    planner.disable_link_collision(contact_links)
    tracking_bias = torch.zeros_like(start.position)
    tilt_bias = torch.zeros_like(start.quaternion)
    tilt_bias[:, 0] = 1.0
    try:
        from benchmark.backends.gsmini.motion import _servo_hand_pose
        controller = _make_pose_controller(env)

        def track_pose(desired, *, aligning=False, screw_frame=None):
            wanted_axis = _rotation_pose(desired.quaternion).transform_points(local_axis)
            actual_axis = _rotation_pose(env.scene["object"].data.root_quat_w).transform_points(local_axis)
            correction = 0.15 * torch.cross(actual_axis, wanted_axis, dim=-1)
            correction = torch.cat((torch.ones_like(correction[:, :1]), correction), dim=-1)
            correction /= correction.norm(dim=-1, keepdim=True)
            tilt_bias.copy_(_rotation_pose(correction).multiply(_rotation_pose(tilt_bias)).quaternion)
            vector = tilt_bias[:, 1:]
            vector *= math.sin(0.125) / vector.norm(dim=-1, keepdim=True).clamp_min(math.sin(0.125))
            tilt_bias[:, :1] = torch.sqrt(1.0 - vector.square().sum(dim=-1, keepdim=True))
            desired = Pose(desired.position + tracking_bias,
                           _rotation_pose(tilt_bias).multiply(_rotation_pose(desired.quaternion)).quaternion)
            if screw_frame is not None:
                axis = _rotation_pose(screw_frame.quaternion).transform_points(local_axis)
                height = ((desired.position - screw_frame.position) * axis).sum(dim=-1, keepdim=True)
                desired.position -= height.clamp_max(0.0) * axis
            grasp = None
            if not aligning:
                grasp = _thread_grasp(env, follow_translation=follow_grasp_translation,
                                      axial_correction_limit=grasp_axial_correction)
            hand_goal = _object_pose_hand_goal(env, desired, grasp=grasp)
            max_joint_step = 0.2
            if screw_frame is not None:
                current = _planner_joint_state(robot, planner)
                result = planner.ik_solver.solve_pose(
                    GoalToolPose.from_poses({"panda_hand": hand_goal}), current,
                    return_seeds=planner.ik_solver.config.num_seeds)
                candidates = result.solution.reshape(env.num_envs, -1, len(planner.joint_names))
                try:
                    solution = _nearest_joint_solution(
                        candidates, result.success.reshape(env.num_envs, -1), current.position,
                        limits=robot.data.soft_joint_pos_limits[:, planner_ids], joint_margin=0.05)
                except RuntimeError:
                    max_joint_step = initial_max_joint_step if stroke == 0 else engaged_max_joint_step
                else:
                    action[:, :arm.action_dim] = arm.position_actions(solution[:, arm_columns])
                    step_env(env, app, action)
                    return
            _servo_hand_pose(env, app, controller, action, hand_goal,
                             center_joints=True, max_joint_step=max_joint_step,
                             joint_margin=0.05)

        align_error = torch.linalg.vector_norm(engage_pose.position - start.position).max().item()
        align_angle = start.angular_distance(engage_pose).max().item()
        align_steps = max(1, math.ceil(
            max(align_error / 0.02, align_angle / 0.1) / env.step_dt,
        ))
        print(f"[THREAD] centering above bore: {align_steps} steps", flush=True)
        for index in range(1, align_steps + 1):
            fraction = index / align_steps
            future = goal_for_duration(tracking_horizon)
            desired = Pose(future.transform_points(approach_relative.position + fraction * approach_delta),
                           future.multiply(engage_relative).quaternion)
            track_pose(desired, aligning=True)

        def measure_alignment():
            aligned = Pose(env.scene["object"].data.root_pos_w,
                           env.scene["object"].data.root_quat_w)
            engage = current_engage()
            radial, axial = _insertion_errors(
                env.task["goals"][0], engage,
                aligned.position[0] - engage.position[0],
            )
            relative = engage.inverse().multiply(aligned).quaternion[0]
            angle = 2 * math.atan2(relative[1:3].norm().item(), relative[[0, 3]].norm().item())
            return radial.item(), axial.item(), angle

        with _precise_bore_planning(planner):
            def correct_bore():
                tracking_bias.add_(0.2 * (current_engage().position
                                         - env.scene["object"].data.root_pos_w))
                tracking_bias.clamp_(-0.003, 0.003)
                track_pose(current_engage(tracking_horizon), aligning=True)

            _align_above_bore(correct_bore, measure_alignment,
                             max_corrections=40,
                             radial_clearance=0.00002)
            aligned = Pose(
                env.scene["object"].data.root_pos_w.clone(),
                env.scene["object"].data.root_quat_w.clone(),
            )
            env.grasp_reference = _tcp_object_pose(env)
            tracking_bias.zero_()
            tilt_bias.zero_()
            tilt_bias[:, 0] = 1.0

            progress_yaw = 0.0

            def screw_goal(angle, goal):
                offset = torch.zeros_like(goal.position)
                offset[:, 2] = max(0.0, thread_height + (angle - progress_yaw) * pitch / (2 * math.pi))
                return Pose(goal.transform_points(offset),
                            _threaded_object_quaternion(goal.quaternion, angle))

            def step_rotation(reference, end_yaw, lead, angular_bias):
                nonlocal thread_height, progress_yaw
                actual = Pose(env.scene["object"].data.root_pos_w,
                              env.scene["object"].data.root_quat_w)
                goal = goal_for_duration(0.0)
                local = goal.inverse().multiply(actual)
                relative = local.quaternion[0]
                measured = 2 * math.atan2(relative[3].item(), relative[0].item())
                measured = _unwrap_thread_angle(measured, reference)
                thread_height = _thread_progress_height(
                    thread_height, local.position[0, 2].item(), progress_yaw - measured)
                progress_yaw = measured
                angle, angular_bias = _thread_rotation_command(measured, end_yaw, lead, angular_bias)
                future = goal_for_duration(tracking_horizon)
                track_pose(screw_goal(angle, future), screw_frame=future)
                return relative, measured, angular_bias

            entry = goal_for_duration(tracking_horizon)
            entry_steps = max(1, math.ceil(
                torch.linalg.vector_norm(aligned.position - entry.position).max().item()
                / (0.02 * env.step_dt)))
            entry_frame = goal_for_duration(0.0)
            entry_relative = entry_frame.inverse().multiply(aligned)
            entry_height = previous_height = entry_relative.position[0, 2].item()
            stalled = 0
            for index in range(1, entry_steps + 1):
                fraction = index / entry_steps
                goal = goal_for_duration(tracking_horizon)
                desired = Pose(goal.transform_points(entry_relative.position * (1 - fraction)), goal.quaternion)
                track_pose(desired)
                actual = goal.inverse().multiply(Pose(
                    env.scene["object"].data.root_pos_w, env.scene["object"].data.root_quat_w))
                commanded = entry_height * (1 - fraction)
                height = actual.position[0, 2].item()
                stalled = stalled + 1 if height - commanded > 0.001 and abs(height - previous_height) < 0.0002 else 0
                previous_height = height
                if stalled >= 2:
                    print(f"[THREAD] measured contact entry at {height:.5f}m", flush=True)
                    break
            thread_height = max(0.0, previous_height)
            env.grasp_reference = _tcp_object_pose(env)

            strokes = [(0.0, yaw)]
            for stroke, (start_yaw, end_yaw) in enumerate(strokes):
                stroke_speed = (angular_speed if stroke == 0
                                else engaged_angular_speed)
                lead = min(stroke_speed * tracking_horizon, rotation_lead_limit)
                steps = max(1, math.ceil(abs(end_yaw - start_yaw) / (stroke_speed * env.step_dt)))
                print(f"[THREAD] stroke {stroke + 1}/{len(strokes)}: "
                      f"{start_yaw:.3f} -> {end_yaw:.3f}rad, {steps} steps", flush=True)
                observed = start_yaw
                angular_bias = 0.0
                for _ in range(8 * steps):
                    _, observed, angular_bias = step_rotation(observed, end_yaw, lead, angular_bias)
                    if success_check():
                        return
                    joints = robot.data.joint_pos[:, arm_ids]
                    limits = robot.data.soft_joint_pos_limits[:, arm_ids]
                    margin = torch.minimum(joints - limits[:, :, 0], limits[:, :, 1] - joints).min().item()
                    if margin < 0.15:
                        if start_yaw - observed < 0.5 or len(strokes) >= 10:
                            raise RuntimeError("Thread rotation exhausted its safe joint travel")
                        end_yaw = observed
                        angular_bias = 0.0
                        strokes.append((end_yaw, yaw))
                        _hold_current_arm_action(env, action)
                        print(f"[THREAD] rewinding at joint margin={margin:.3f}rad", flush=True)
                        break
                    if observed <= end_yaw + 0.03:
                        break
                else:
                    raise RuntimeError(f"Thread rotation stalled at {observed:.3f}rad before {end_yaw:.3f}rad")
                for _ in range(40):
                    _, _, angular_bias = step_rotation(end_yaw, end_yaw, lead, angular_bias)
                    if success_check():
                        return
                    actual = Pose(env.scene["object"].data.root_pos_w,
                                  env.scene["object"].data.root_quat_w)
                    if actual.angular_distance(screw_goal(end_yaw, goal_for_duration(0.0))).max().item() < 0.03:
                        break
                if stroke + 1 < len(strokes):
                    regrasp(start_yaw - end_yaw)
                    tilt_bias.zero_()
                    tilt_bias[:, 0] = 1.0
    finally:
        planner.enable_link_collision(contact_links)

    actual = Pose(env.scene["object"].data.root_pos_w,
                  env.scene["object"].data.root_quat_w)
    future = goal_for_duration(0.0)
    target_pose = Pose(future.position, _threaded_object_quaternion(future.quaternion, yaw))
    radial, axial = _insertion_errors(
        env.task["goals"][0], target_pose,
        actual.position[0] - target_pose.position[0],
    )
    angle = actual.angular_distance(target_pose).max().item()
    if radial.item() > 0.003 or axial.item() > 0.003 or angle > 0.05:
        raise RuntimeError(
            f"cuRobo IK insertion endpoint error: radial={radial.item():.4f}m, "
            f"axial={axial.item():.4f}m, angle={angle:.3f}rad"
        )


def _in_hand_object_pose(tcp_position, tcp_quaternion, local_quaternion,
                         grasp_point_local, scale):
    """Place the asset's authored grasp point at the GelSight pad midpoint."""
    import torch
    from curobo.types import Pose

    object_quaternion = _rotation_pose(tcp_quaternion).multiply(
        _rotation_pose(local_quaternion)).quaternion
    grasp_offset = Pose(torch.zeros_like(tcp_position), object_quaternion).transform_points(
        grasp_point_local * scale)
    return tcp_position - grasp_offset, object_quaternion


def _initialize_in_hand(env, task: dict):
    """Apply the documented grasp as an episode reset, before recording actions."""
    import torch

    contract = task["reset_contract"]
    obj = env.scene["object"]
    tcp = env.scene["ee_frame"].data
    object_name = task["obj_of_interest"][0]
    spec = task["objects"][object_name]
    tcp_quat = tcp.target_quat_w[:, 0]
    dtype = obj.data.root_pos_w.dtype
    device = env.device
    grasp_point = contract["grasp_point_local"]
    grasp_local = torch.tensor(grasp_point, device=device, dtype=dtype).expand(env.num_envs, 3)
    scale = torch.tensor(spec["scale"], device=device, dtype=dtype).expand(env.num_envs, 3)
    local_quaternion = torch.tensor(
        contract["in_hand_object_local_quat_wxyz"],
        device=device, dtype=tcp_quat.dtype,
    ).expand_as(tcp_quat)
    center, object_quat = _in_hand_object_pose(
        tcp.target_pos_w[:, 0],
        tcp_quat, local_quaternion, grasp_local, scale,
    )
    obj.write_root_pose_to_sim(torch.cat((center, object_quat), dim=-1))
    obj.write_root_velocity_to_sim(torch.zeros((env.num_envs, 6), device=env.device))
    return object_quat.clone()


def _check_insertion_motion(env, task: dict, target_name: str):
    """Abort a descending trajectory on lateral drift or loss of the physical grasp."""
    import math
    import torch

    goal = task["goals"][0]
    threading = task["episode_config"]["expert_family"] == "tactile_threading"
    xy_threshold = goal["thread_engage_xy_threshold"] if threading else goal["xy_threshold"]
    position = env.scene["object"].data.root_pos_w[0]
    desired_pose = _task_object_goal(env, task, target_name)
    desired = desired_pose.position[0]
    delta = position - desired
    lateral_error, _ = _insertion_errors(goal, desired_pose, delta)
    opening = _gripper_opening(env)[0]
    motion_xy_threshold = env.insertion_motion_xy_threshold
    if threading:
        rim_clearance = torch.dot(
            position - env.thread_rim_world[0], env.thread_axis_world[0]).item()
        if not math.isfinite(rim_clearance):
            raise RuntimeError("Non-finite thread rim clearance during insertion")
        if rim_clearance > 0.003:
            motion_xy_threshold = max(motion_xy_threshold, 0.02)
        else:
            motion_xy_threshold = min(
                motion_xy_threshold, goal["thread_engage_xy_threshold"])
    finite = torch.isfinite(torch.cat((position, desired, opening.reshape(1), lateral_error.reshape(1)))).all()
    valid = finite & (lateral_error <= motion_xy_threshold) & (opening > 0.001)
    if env.grasp_reference is None:
        tcp = env.scene["ee_frame"].data.target_pos_w[0, 0]
        valid &= torch.linalg.vector_norm(tcp - position) <= 0.045
    if not valid.item():
        radial = lateral_error.item()
        gap = torch.linalg.vector_norm(
            env.scene["ee_frame"].data.target_pos_w[0, 0] - position).item()
        error_type = GoalNotReached if finite.item() and math.isfinite(gap) else RuntimeError
        raise error_type(
            f"Insertion stopped: radial={radial:.4f}m/{motion_xy_threshold:.4f}m "
            f"(final tolerance={xy_threshold:.4f}m), "
            f"xyz={delta.tolist()}, "
            f"gripper_opening={opening.item():.4f}m, tcp_gap={gap:.4f}m, "
            f"grasp_reference={env.grasp_reference is not None}"
        )


def settle_tabletop_scene(env, app, action, task: dict) -> None:
    """Reuse collection settling parameters and checks during policy evaluation."""
    from benchmark.backends.gsmini.execution import settle_object

    expert_family = task["episode_config"]["expert_family"]
    tube_task = expert_family == "tube"
    if expert_family == "tactile_sorting":
        from benchmark.backends.gsmini.execution import settle_scene as _settle_scene
        _settle_scene(env, app, action, task)
    elif expert_family == "key":
        settle_object(env, app, action, max_displacement=0.06)
    elif expert_family == "tactile_threading":
        settle_object(env, app, action, max_seconds=5.0,
                      max_angular_speed=0.1, require_velocity_quiet=True)
        _verify_pose_stability(
            env, app, action, context="Bulb source before grasp",
            max_position_drift=0.0005, max_orientation_drift=0.01,
            max_wait_seconds=10.0,
        )
    else:
        source_name = task["obj_of_interest"][0].replace("test_tube_insert_", "test_tube_base_source_")
        settle_object(
            env, app, action,
            max_seconds=5.0 if tube_task else 1.5,
            # The tube's reset deliberately suspends it above its source.
            # Bound its motion around the support, rather than counting
            # the authored drop as motion away from the tabletop.
            initial_position=(env.scene[source_name].data.root_pos_w
                              if tube_task else None),
            max_displacement=0.05 if tube_task else 0.03,
            require_drop=False,
        )


def make_tabletop_environment_config(seed: int, task: dict, *, recorded_contract=None):
    """Build the same task configuration for expert collection and policy evaluation."""
    cfg = _make_env_cfg(seed, task, recorded_contract=recorded_contract)
    if task["episode_config"]["expert_family"] == "tube":
        # Resolve the light tube's clamped contacts without alternating-step slip.
        cfg.scene.robot.spawn.articulation_props.solver_velocity_iteration_count = 4
    cfg.scene.wristview.update_latest_camera_pose = False
    if task["episode_config"]["expert_family"] == "tactile_threading":
        cfg.episode_length_s = 180.0
    if recorded_contract is None:
        _configure_bulb_gripper(cfg, task)
    return cfg


def make_tabletop_recording_env(cfg, *, verify_housing_clearance=False):
    """Record pre-action observations, then check the grasp, insertion and goal in order."""
    from isaaclab.envs import ManagerBasedRLEnv

    class RecordingEnv(GSminiRuntimeMixin, ManagerBasedRLEnv):
        episode = None
        inserting = False
        expert_success_monitor = None

        def step(self, action):
            _prepare_recording_step(self, action)
            result = super().step(action)
            if verify_housing_clearance and self.episode is not None:
                _verify_sorting_housing_clearance(self)
            if self.grasp_reference is not None:
                _check_grasp_motion(self)
            if self.inserting:
                _check_insertion_motion(self, self.task, self.target_name)
            monitor = self.expert_success_monitor
            self.expert_step_result = monitor.update() if monitor is not None else None
            return result

    return RecordingEnv(cfg=cfg)


def run(app, seed: int, output: Path, task: dict, *, suite: str,
        session: GSminiCollectionSession | None = None):
    public_task_id = task["task_id"]
    gsmini_base0 = (suite, public_task_id) == ("tac_precision", 0)
    expert_family = task["episode_config"]["expert_family"]
    gsmini_threading = expert_family == "tactile_threading"
    in_hand = (task.get("reset_contract") or {}).get("mode") == "in_hand"
    if gsmini_threading and not in_hand:
        raise ValueError("The tabletop threading expert requires an in_hand reset")

    import math
    import torch
    from curobo.types import Pose
    from benchmark.backends.gsmini.execution import execute_trajectory, hold, plan_grasp, settle_object, step_env, verify_grasp
    from benchmark.backends.gsmini.workspace import read_collision_world, update_collision_world

    goal = task["goals"][0]
    adaptive_insertion = expert_family in ("hdmi", "gear", "tactile_reorientation", "tactile_insertion")
    monitor_after_release = adaptive_insertion or gsmini_threading or expert_family == "key"
    angled_insertion = "insertion_entry_local" in goal
    object_name, target_name = task["obj_of_interest"][0], task["targets"][0]
    obstacles = tuple(name for name in task["objects"]
                      if name != object_name and (not in_hand or name != target_name))

    with ExitStack() as resources:
        if session is None or session.env is None:
            cfg = make_tabletop_environment_config(seed, task)
            env = make_tabletop_recording_env(
                cfg, verify_housing_clearance=expert_family == "tactile_sorting")
            env.task, env.target_name = task, target_name
            if not gsmini_threading:
                env.compact_trajectory = True
                env.motion_tracking_wait_s = 1.0
                env.motion_tracking_tolerance_rad = 0.005
                env.motion_insertion_tracking_tolerance_rad = 0.005
                if not gsmini_base0:
                    env.motion_free_settle_s = 0.0
                    env.motion_insertion_tracking_tolerance_rad = 0.05 if expert_family == "tactile_reorientation" else 0.10
            initialize_task_environment(session.resources if session is not None else resources,
                                       env, seed, task=task)
            if session is not None:
                session.env = env
        else:
            env = session.env
            env.task, env.target_name = task, target_name
            session.reset(seed)
        if expert_family == "tactile_insertion":
            env.insertion_motion_xy_threshold = max(
                goal["xy_threshold"], 0.003)
        elif expert_family == "tactile_threading":
            # Allow brief rim contact while each cuRobo threading waypoint is corrected;
            # final insertion still uses the task's stricter 3 mm tolerance.
            env.insertion_motion_xy_threshold = max(
                goal["xy_threshold"], goal["thread_engage_xy_threshold"] + 0.004)
        else:
            env.insertion_motion_xy_threshold = goal["xy_threshold"]
        scene = env.scene

        def initialize_thread_geometry():
            _, target_max = _asset_geometry(task["objects"][target_name]["type"])
            target = env.scene[target_name].data
            rim_local = torch.tensor(
                [[0.0, 0.0, target_max[2] * task["objects"][target_name]["scale"][2]]],
                device=env.device, dtype=target.root_pos_w.dtype,
            ).expand_as(target.root_pos_w)
            env.thread_rim_world = Pose(
                target.root_pos_w, target.root_quat_w,
            ).transform_points(rim_local)
            env.thread_axis_world = _rotation_pose(target.root_quat_w).transform_points(
                torch.tensor([[0.0, 0.0, 1.0]], device=env.device,
                             dtype=target.root_pos_w.dtype).expand_as(target.root_pos_w)
            )
        action, _ = prepare_tabletop_episode(
            env, app, task, seed,
            after_reset=initialize_thread_geometry if gsmini_threading else None)
        if gsmini_threading:
            env.expert_success_monitor = TaskSuccessMonitor(env, task, suite=suite)
        if in_hand:
            env.grasp_reference = _tcp_object_pose(env)
        source = scene["object"].data.root_pos_w.clone()
        print(f"[RESET] {suite}:{public_task_id} {task['task_name']}; "
              f"object={source.tolist()}, target_root="
              f"{scene[target_name].data.root_pos_w.tolist()}", flush=True)
        world_objects = (("Table",) if not in_hand else ()) + obstacles
        world = read_collision_world(env, world_objects)
        payload_world = read_collision_world(env, (*world_objects, object_name))
        if in_hand:
            full_payload_world = read_collision_world(
                env, _retreat_collision_objects(obstacles, target_name, object_name))
            payload_worlds = (payload_world, full_payload_world)
        else:
            payload_worlds = (payload_world,)
        planner_options = {"velocity_scale": _planner_velocity_scale(expert_family),
                           "num_trajopt_seeds": 1 if gsmini_base0 else None}
        planner = resources.enter_context(collection_motion_planner(
            env, seed, world, *payload_worlds, session=session, **planner_options))

        _start_episode(resources, env, output, suite, seed,
                                task=task,
                                extra_env_args={
                                    "search_policy": "independent seeded physical-slot permutation",
                                    "expert_target_source": "post-contact task metadata teacher; not tactile-only recognition",
                                } if expert_family == "tactile_sorting" else (
                                    {"planner_seed": session.planner_seed,
                                     "collection_session": True} if session is not None else {}))
        grasp_distance_limit = 0.045
        if expert_family == "tactile_sorting":
            source_height = _search_sorting_ball(resources, env, app, planner, action, task, seed, suite=suite)
            # Record one held step after the lift; the shared monitor grades this final state.
            step_env(env, app, action)
        elif not in_hand:
            grasp_position = _geometric_grasp_position(env, task, suite=suite)
            print(f"[GRASP] physical bounds center={grasp_position.tolist()}", flush=True)
            grasp_quaternion = None
            if expert_family in ("key", "tactile_reorientation"):
                # The key head is wider across X than the closed GelSight pad gap.
                grasp_quaternion = (0.0, 2**-0.5, 2**-0.5, 0.0)
            elif expert_family == "tactile_search":
                grasp_quaternion = (0.0, math.cos(math.pi / 8), math.sin(math.pi / 8), 0.0)
            if expert_family == "tactile_reorientation":
                _grasp_horizontal_peg(env, app, planner, action, grasp_position, grasp_quaternion)
                grasp_gap = torch.linalg.vector_norm(env.grasp_reference.position, dim=-1).max().item()
                grasp_distance_limit = max(0.045, grasp_gap + 0.015)
            else:
                grasp = plan_grasp(env, planner, grasp_position=grasp_position,
                                   lift_offset=-0.12, grasp_quaternion=grasp_quaternion)
                tracking_error = 0.05 if gsmini_base0 else 0.005
                execute_trajectory(env, app, grasp, "approach", action,
                                   settle_seconds=0.0, tracking_wait_s=1.0,
                                   max_tracking_error=tracking_error)
                # Thin connectors must reach the grasp height before the fingers close.
                execute_trajectory(env, app, grasp, "grasp", action,
                                   settle_seconds=0.0, tracking_wait_s=1.0,
                                   max_tracking_error=0.0005 if expert_family == "hdmi" else tracking_error)
                if gsmini_base0:
                    close_steps = round(0.35 / env.step_dt)
                    for index in range(1, close_steps + 1):
                        action[:, -1] = 1.0 - 2.0 * index / close_steps
                        step_env(env, app, action)
                    hold(env, app, action, 0.15)
                else:
                    action[:, -1] = -1.0
                    hold(env, app, action, 0.5)
                env.grasp_reference = _tcp_object_pose(env)
                grasp_gap = torch.linalg.vector_norm(env.grasp_reference.position, dim=-1).max().item()
                if expert_family != "hdmi":
                    grasp_distance_limit = max(0.045, grasp_gap + 0.015)
                execute_trajectory(env, app, grasp, "lift", action,
                                   settle_seconds=0.0, tracking_wait_s=1.0,
                                   max_tracking_error=tracking_error)
            verify_grasp(env, app, action,
                         source[:, 2],
                         min_height=0.06, max_distance=grasp_distance_limit,
                         min_opening=0.001,
                         seconds=1.0 if expert_family == "tactile_reorientation" else env.step_dt)
        if expert_family in ("tactile_search", "tactile_sorting"):
            if expert_family == "tactile_search":
                target = scene[target_name].data.root_pos_w
                current_distance = torch.linalg.vector_norm(
                    scene["object"].data.root_pos_w - target, dim=-1).item()
                if current_distance < minimum_retrieval_distance(goal):
                    direction = source[:, :2] - target[:, :2]
                    direction /= torch.linalg.vector_norm(
                        direction, dim=-1, keepdim=True,
                    ).clamp_min(1e-6)
                    destination = scene["object"].data.root_pos_w.clone()
                    destination[:, :2] = target[:, :2] + direction * 0.16
                    destination[:, 2] = max(destination[0, 2].item(), source[0, 2].item() + 0.12)
                    _attach_payload_for_planning(env, planner, obstacles, read_collision_world,
                                                 object_name)
                    _move_object_pose(env, app, planner, action,
                                      Pose(destination, scene["object"].data.root_quat_w.clone()),
                                      "retrieval")
                    verify_grasp(
                        env, app, action, source[:, 2], min_height=0.06,
                        max_distance=grasp_distance_limit, min_opening=0.001,
                    )
            env.expert_success_monitor = TaskSuccessMonitor(
                env, task, suite=suite,
                source_height=source_height if expert_family == "tactile_sorting" else None,
                object_center_local=env.grasp_center_local if expert_family == "tactile_sorting" else None)
            verify_task_success(
                env, app, action, task, suite=suite)
            print(f"[SUCCESS] {suite}:{public_task_id} held goal; saved {output}", flush=True)
            return
        if expert_family == "tactile_reorientation":
            _reorient_peg(env, app, action)
        direct_approach = expert_family in ("hdmi", "tactile_insertion")
        include_target = direct_approach or gsmini_threading
        _attach_payload_for_planning(
            env, planner, (*obstacles, target_name) if include_target else obstacles,
            read_collision_world, object_name, include_table=not in_hand or include_target)
        shortcut_transfer = False
        if direct_approach:
            from benchmark.backends.gsmini.environment import PlanningFailed

            direct_goal = _task_object_goal(env, task, target_name)
            direct_position = direct_goal.position.clone()
            direct_position[:, 2] += 0.05
            try:
                _move_object_pose(env, app, planner, action,
                                  Pose(direct_position, direct_goal.quaternion), "transfer",
                                  allow_gripper_contact=expert_family != "hdmi")
            except PlanningFailed:
                print("[TRANSFER] Direct approach blocked; retaining the staged route", flush=True)
            else:
                shortcut_transfer = True

        if in_hand and not gsmini_threading and not shortcut_transfer:
            object_data = scene["object"].data
            clearance = object_data.root_pos_w.clone()
            clearance[:, 2] += 0.08
            _move_object_pose(
                env, app, planner, action,
                Pose(clearance, object_data.root_quat_w.clone()), "reset_clearance",
            )
            planner.attachment_manager.detach()
            _attach_payload_for_planning(
                env, planner, obstacles, read_collision_world, object_name,
                include_table=True,
            )

        object_goal = _task_object_goal(env, task, target_name)
        if gsmini_base0:
            transfer, _ = _bore_staging_pose(env, goal, object_goal, target_name)
        else:
            transfer_quaternion = (object_goal.quaternion
                                   if (expert_family in ("tactile_reorientation", "tactile_threading") or
                                       ("expected_object_local_quat" in goal and not in_hand
                                        and not angled_insertion))
                                   else scene["object"].data.root_quat_w)
            above = object_goal.position.clone()
            if gsmini_threading:
                above[:, 2] += goal["thread_engagement_range"][1]
            else:
                above[:, 2] += 0.05 if in_hand or shortcut_transfer else 0.10
            transfer = Pose(above, transfer_quaternion)
        if shortcut_transfer:
            transfer = Pose(transfer.position, object_goal.quaternion)
        else:
            _move_object_pose(env, app, planner, action, transfer, "transfer")
        if not angled_insertion:
            stage_tolerance = min(0.003, 0.5 * goal["xy_threshold"])
            for attempt in range(3):
                stage_error = scene["object"].data.root_pos_w - transfer.position
                stage_radial = torch.linalg.vector_norm(stage_error[:, :2], dim=-1).max().item()
                stage_angle = Pose(
                    quaternion=scene["object"].data.root_quat_w).angular_distance(
                        Pose(quaternion=transfer.quaternion)).max().item()
                print(f"[ALIGN] stage radial={stage_radial:.4f}m, "
                      f"angle={stage_angle:.3f}rad", flush=True)
                if stage_radial <= stage_tolerance and stage_angle <= 0.03:
                    break
                if attempt == 2:
                    raise RuntimeError("Could not align the held object above its target")
                _move_object_pose(env, app, planner, action, transfer, "target_align")
        planner.attachment_manager.detach()
        _attach_payload_for_planning(
            env, planner, obstacles, read_collision_world, object_name,
            excluded_obstacle_names=(target_name,))
        if in_hand and "expected_object_local_quat" in goal and not shortcut_transfer:
            _move_object_pose(
                env, app, planner, action,
                Pose(transfer.position, object_goal.quaternion), "target_align",
                repeat_factor=1,
            )
            for attempt in range(3):
                current = scene["object"].data.root_pos_w
                radial = torch.linalg.vector_norm(
                    current[:, :2] - transfer.position[:, :2], dim=-1).max().item()
                print(f"[ALIGN] after rotation radial={radial:.4f}m", flush=True)
                if radial <= min(0.003, goal["xy_threshold"]):
                    break
                if attempt == 2:
                    raise RuntimeError("Could not recenter the held object after rotation")
                _move_object_pose(
                    env, app, planner, action,
                    Pose(transfer.position, object_goal.quaternion), "target_align",
                    repeat_factor=3,
                )
        env.inserting = True
        insertion_label = "angled_insertion" if angled_insertion else "insertion"
        insertion_options = {}
        if adaptive_insertion:
            insertion_options["settle_seconds"] = 0.0
        try:
            if angled_insertion:
                bore_stage_pose, axis = _bore_staging_pose(env, goal, object_goal, target_name)
                env.inserting = False
                if not gsmini_base0:
                    _move_object_pose(env, app, planner, action, bore_stage_pose, "bore_align",
                                      **insertion_options)
                for attempt in range(3):
                    stage_error = (scene["object"].data.root_pos_w - bore_stage_pose.position)[0]
                    stage_axial = torch.dot(stage_error, axis[0])
                    stage_radial = torch.linalg.vector_norm(
                        stage_error - stage_axial * axis[0]).item()
                    stage_angle = Pose(
                        quaternion=scene["object"].data.root_quat_w).angular_distance(
                            Pose(quaternion=bore_stage_pose.quaternion)).item()
                    if not math.isfinite(stage_radial) or not math.isfinite(stage_angle):
                        raise RuntimeError("Non-finite held tube alignment above the inclined bore")
                    print(f"[BORE] staged radial={stage_radial:.4f}m, "
                          f"angle={stage_angle:.3f}rad", flush=True)
                    if stage_radial <= 0.003 and stage_angle <= 0.03:
                        break
                    if attempt == 2:
                        raise GoalNotReached("Could not align the held tube above the inclined bore")
                    _move_object_pose(env, app, planner, action, bore_stage_pose, "bore_align",
                                      **insertion_options)
                planner.attachment_manager.detach()
                _attach_payload_for_planning(
                    env, planner, obstacles, read_collision_world, object_name,
                    excluded_obstacle_names=(target_name,),
                )
                env.inserting = True
            elif expert_family == "tactile_threading":
                engage = object_goal.position.clone()
                engage[:, 2] += goal["thread_engagement_range"][1]
                engage_pose = Pose(engage, object_goal.quaternion)
                for attempt in range(3):
                    if attempt > 0:
                        _move_object_pose(env, app, planner, action, engage_pose, "insertion")
                    actual = Pose(scene["object"].data.root_pos_w,
                                  scene["object"].data.root_quat_w)
                    radial, axial = _insertion_errors(
                        goal, engage_pose,
                        actual.position[0] - engage_pose.position[0])
                    angle = actual.angular_distance(engage_pose).max().item()
                    if radial.item() <= 0.001 and axial.item() <= 0.001 and angle <= 0.03:
                        break
                    if attempt == 2:
                        raise RuntimeError(
                            f"Bulb did not align above socket rim: radial={radial.item():.4f}m, "
                            f"axial={axial.item():.4f}m, angle={angle:.3f}rad")
                    print(f"[THREAD] correcting rim approach {attempt + 1}: "
                          f"radial={radial.item():.4f}m, axial={axial.item():.4f}m, "
                          f"angle={angle:.3f}rad", flush=True)
            if gsmini_base0:
                env.insertion_path_scale = 10.0
                insertion_options["settle_seconds"] = env.step_dt
                env.expert_success_monitor = TaskSuccessMonitor(env, task, suite=suite)
            if expert_family == "tactile_threading":
                from benchmark.tasks.dynamic.gsmini import _regrasp_threaded_bulb

                def future_thread_goal(duration):
                    return Pose(object_goal.position.clone(), object_goal.quaternion.clone())

                def regrasp_thread(angle):
                    env.inserting = False
                    try:
                        _regrasp_threaded_bulb(
                            env, app, action, future_thread_goal, angle,
                            suite=suite, close_command=-1.0,
                            lift_speed=0.3, rewind_speed=3.5, max_joint_step=0.3,
                            rewind_max_joint_step=0.4,
                            joint_margin=0.05,
                            gripper_speed=10.0,
                            radial_limit=goal["xy_threshold"],
                            tilt_limit=math.acos(goal["axis_alignment_threshold"]),
                        )
                    finally:
                        env.inserting = True

                def threaded_success():
                    reached = env.expert_success_monitor.geometry()["success"]
                    if reached:
                        _hold_current_arm_action(env, action)
                    return reached

                _execute_threaded_insertion(
                    env, app, planner, action, engage_pose, object_goal.position,
                    object_goal.quaternion, goal_for_duration=future_thread_goal,
                    regrasp=regrasp_thread, success_check=threaded_success, tracking_horizon=0.2,
                    angular_speed=2.5, engaged_angular_speed=2.5, rotation_lead_limit=0.45,
                    engaged_max_joint_step=0.3, initial_max_joint_step=0.3,
                )
            elif expert_family in ("tactile_reorientation", "tactile_insertion") or angled_insertion:
                # Replan in short moves so contact cannot push the held object
                # sideways between the entry and seated pose.
                start = scene["object"].data.root_pos_w.clone()
                distance = torch.linalg.vector_norm(
                    object_goal.position - start, dim=-1).max().item()
                segment_length = 0.01 if expert_family == "tactile_insertion" else 0.04 if expert_family == "tactile_reorientation" else 0.02
                segments = max(1, math.ceil(distance / segment_length))
                segment_options = dict(insertion_options)
                for index in range(1, segments + 1):
                    pose = Pose(start + (object_goal.position - start) * (index / segments),
                                object_goal.quaternion)
                    if expert_family in ("tactile_reorientation", "tactile_insertion"):
                        segment_options["settle_seconds"] = (
                            0.2 if expert_family == "tactile_insertion" and index < segments else 0.0)
                    with _precise_bore_planning(planner) if angled_insertion else nullcontext():
                        _move_object_pose(env, app, planner, action, pose, insertion_label,
                                          **segment_options)
            else:
                _move_object_pose(env, app, planner, action, object_goal, insertion_label,
                                  **insertion_options)
            if expert_family == "key":
                # The nominal key goal leaves its tip 0.6 mm above the lock floor.
                # Seat it while still supported so it cannot tip during release.
                seated = object_goal.position.clone()
                seated[:, 2] -= 0.0006
                _move_object_pose(env, app, planner, action,
                                  Pose(seated, object_goal.quaternion), insertion_label,
                                  **insertion_options)
            if adaptive_insertion:
                settle_object(env, app, action,
                              max_seconds=1.5 if expert_family == "tactile_insertion" else 1.0, require_drop=False)
        finally:
            env.inserting = False
        if gsmini_threading:
            hold(env, app, action, 0.5)
        if angled_insertion:
            if not gsmini_base0:
                env.expert_success_monitor = TaskSuccessMonitor(env, task, suite=suite)
            result = verify_task_success(
                env, app, action, task, suite=suite)
            xy, dz = result["xy_error_m"], result["axial_error_m"]
            print(f"[SUCCESS] {suite}:{public_task_id} physically held in the target; "
                  f"xy={xy:.4f}m dz={dz:.4f}m; saved {output}", flush=True)
            return
        env.grasp_reference = None
        if monitor_after_release:
            _open_gripper(env, app, action, require_fully_open=False)
            if gsmini_threading:
                # The next sample starts the post-release window with the full turn history.
                env.expert_success_monitor.stable_steps = 0
            else:
                env.expert_success_monitor = TaskSuccessMonitor(env, task, suite=suite)
        else:
            action[:, -1] = 1.0
            hold(env, app, action, 0.5)
        planner.attachment_manager.detach()
        update_collision_world(planner, read_collision_world(
            env, _retreat_collision_objects(obstacles, target_name, object_name)))
        retreat = scene["ee_frame"].data.target_pos_w[:, 0].clone()
        retreat[:, 2] += 0.10
        _move(env, app, planner, action, retreat, "retreat",
              allow_gripper_contact=False)
        if task["episode_config"]["post_release_settle"]:
            settle_object(env, app, action, max_seconds=5.0, require_drop=False)
        if not monitor_after_release:
            env.expert_success_monitor = TaskSuccessMonitor(env, task, suite=suite)
        result = verify_task_success(
            env, app, action, task, suite=suite)
        xy, dz = result["xy_error_m"], result["axial_error_m"]
        print(f"[SUCCESS] {suite}:{public_task_id} physical insertion xy={xy:.4f}m "
              f"dz={dz:.4f}m; saved {output}", flush=True)

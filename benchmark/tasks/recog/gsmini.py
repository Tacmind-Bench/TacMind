"""Collect tactile recognition episodes with Franka + GSmini."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from functools import partial
from pathlib import Path

from benchmark.tasks.success import GoalNotReached, TaskSuccessMonitor, minimum_retrieval_distance, verify_task_success
from benchmark.catalog import candidate_names as _candidate_names, get_task, is_tabletop_task, recognition_goal
from benchmark.backends.gsmini.environment import (
    GSminiCollectionSession, _align_grasp_point_to_pads, _make_env_cfg, initialize_task_environment,
)
from benchmark.backends.gsmini.episode import prepare_tabletop_episode
from benchmark.backends.gsmini import geometry
from benchmark.backends.gsmini.motion import (
    _attach_payload_for_planning, _gripper_opening, _make_pose_controller, _move,
    _move_object_pose, _open_gripper, _servo_hand_pose, _tcp_object_pose, collection_motion_planner,
)
from benchmark.backends.gsmini.recording import _start_episode


def _search_order(candidate_count: int, seed: int):
    """Use a separate RNG stream so reset permutations cannot reveal the target."""
    import random

    # Preserve the historical stream so reclassification cannot change search order.
    return random.Random(f"tac_blind/search/{seed}").sample(range(candidate_count), candidate_count)


def _hold_fuse(env, app, planner, action):
    """Lift the candidate clear of its support and keep it grasped for half a second."""
    from benchmark.backends.gsmini.execution import verify_grasp

    frame = env.scene["ee_frame"].data
    seated = frame.target_pos_w[:, 0].clone()
    quaternion = frame.target_quat_w[0, 0].tolist()
    initial_z = env.scene["object"].data.root_pos_w[:, 2].clone()
    raised = seated.clone()
    raised[:, 2] += 0.015
    _move(env, app, planner, action, raised, "probe_lift", quaternion=quaternion,
          allow_gripper_contact=True)
    verify_grasp(env, app, action, initial_z, min_height=0.0075, max_distance=0.10,
                 min_opening=0.01, seconds=0.5)
    _move(env, app, planner, action, seated, "probe_lower", quaternion=quaternion,
          allow_gripper_contact=True)


@contextmanager
def _candidate_binding(env, name: str, target_name: str):
    """Bind existing grasp helpers to a candidate without writing physical state."""
    if name == target_name:
        yield
        return
    objects = env.scene.rigid_objects
    objects["object"], objects[name] = objects[name], objects["object"]
    try:
        yield
    finally:
        objects["object"], objects[name] = objects[name], objects["object"]


def _search_until_match(order, probe, release):
    """Keep rejected contacts in the trajectory before testing the next slot."""
    for slot in order:
        if probe(slot):
            return slot
        release()
    raise RuntimeError("Recog search exhausted candidates without recognizing the target")


def _search_by_score(order, probe, release):
    """Measure every candidate and leave the highest-scoring one in the gripper."""
    import math

    scores = {}
    for slot in order:
        if scores:
            release()
        value = float(probe(slot))
        if not math.isfinite(value):
            raise RuntimeError("Recog search received an invalid tactile measurement")
        scores[slot] = value
    if len(scores) < 2:
        raise RuntimeError("Recog comparison requires at least two contact measurements")
    best = max(scores, key=scores.get)
    if best != slot:
        release()
        probe(best)
    return best


def _has_candidate_contact(forces, min_force_n):
    """Check both contact forces, rejecting invalid sensor readings."""
    import torch

    if not torch.isfinite(forces).all():
        raise RuntimeError(f"Recog search received non-finite contact forces: {forces.tolist()}")
    return (forces.norm(dim=-1) > min_force_n).all()


def _verify_candidate_contact(forces, *, min_force_n=0.0):
    """A missed grasp is an execution failure, never a negative identity label."""
    if not _has_candidate_contact(forces, min_force_n):
        raise GoalNotReached(f"Recog search lacks bilateral contact above {min_force_n:g} N: {forces.tolist()}")


def _configure_search_recording(env, candidates, slots):
    """Record candidate-filtered forces and labels outside policy observations."""
    import torch

    env.search_slot, env.search_phase, env.search_match = -1, 0, -1

    def candidate_forces(slot):
        if slot < 0:
            return torch.zeros((2, 3), device=env.device)
        contact_index = candidates.index(slots[slot])
        return torch.stack([
            env.scene[f"gsmini_{side}_contact"].data.force_matrix_w[
                0, :, contact_index, :].sum(dim=0)
            for side in ("left", "right")])

    def record_search(episode):
        episode.add("search/slot", torch.tensor(env.search_slot))
        episode.add("search/phase", torch.tensor(env.search_phase))
        episode.add("search/post_contact_match", torch.tensor(env.search_match))
        episode.add("search/contact_force_w", candidate_forces(env.search_slot).detach())

    env.record_task_observations = record_search
    return candidate_forces


def _release_search_candidate(env, app, planner, action, attempts, *, wait_open=False,
                              retreat_height=0.12):
    """Open and retreat before restoring the candidate binding and search label."""
    from benchmark.backends.gsmini.execution import hold

    env.search_phase = 2
    if wait_open:
        _open_gripper(env, app, action)
    else:
        action[:, -1] = 1.0
        hold(env, app, action, 0.5)
    tcp = env.scene["ee_frame"].data
    retreat = tcp.target_pos_w[:, 0].clone()
    retreat[:, 2] += retreat_height
    _move(env, app, planner, action, retreat, "search_retreat",
          quaternion=tcp.target_quat_w[0, 0].tolist(), allow_gripper_contact=True)
    attempts.close()
    env.search_match = -1


def _placement_pose(env, task: dict, goal: dict):
    """Place the object over the task region using USD bounds and authored offsets."""
    import torch
    from curobo.types import Pose

    target_name = goal["target"]
    object_data = env.scene["object"].data
    target_data = env.scene[target_name].data
    center = geometry._object_center_local(env, task, goal.get("ref_local_offset"))
    local_center = center.expand_as(object_data.root_pos_w)
    center_offset = Pose(
        torch.zeros_like(object_data.root_pos_w), object_data.root_quat_w,
    ).transform_points(local_center)
    position = target_data.root_pos_w - center_offset

    relationship = goal["relationship"]
    if relationship == "retrieved_from":
        station = target_data.root_pos_w[0]
        robot = env.scene["robot"].data.root_pos_w[0]
        # Release beside the station so the descent leaves room at the folded elbow.
        forward = station[:2] - robot[:2]
        side = torch.stack((-forward[1], forward[0]))
        side /= torch.linalg.vector_norm(side).clamp_min(1e-6)
        reach = max(0.19, minimum_retrieval_distance(goal) + 0.04)
        position[0, :2] = station[:2] + side * reach - center_offset[0, :2]
        _, support = geometry._collision_z_bounds(env, "Table")
    elif relationship == "on":
        _, support = geometry._collision_z_bounds(env, target_name)
    elif relationship == "in":
        # Lower the held object into the container before release; settling is
        # still resolved by PhysX contact, not by moving it to the floor.
        floor, _ = geometry._collision_z_bounds(env, target_name)
        support = floor + 0.01
    else:
        raise ValueError(f"Unsupported TacRecog relationship: {relationship}")

    position[:, 2] = support - geometry._object_bottom_offset(env, task) + 0.003
    return Pose(position, object_data.root_quat_w.clone())


def _grasp_point(env, task: dict, *, support_clearance: float = 0.0):
    """Place the pinch at the object center with clearance for its support."""
    from curobo.types import Pose

    object_name = task["obj_of_interest"][0]
    spec = task["objects"][object_name]
    object_data = env.scene["object"].data
    point = Pose(object_data.root_pos_w, object_data.root_quat_w).transform_points(
        geometry._object_center_local(env, task).expand_as(object_data.root_pos_w))
    # Sorting balls sit recessed in a tray, so the housing cannot reach their equator.
    if spec["type"].startswith("blind_cap_") or task.get("reset_contract", {}).get("mode") == "ball_sorting":
        point[:, 2] += 0.008 * float(spec["scale"][2])
    elif spec["type"].startswith(("factory_nut_", "blind_service_token_", "blind_fuse_")):
        # Clear the support with the housing, accounting for the object's height.
        minimum, maximum = geometry._asset_geometry(spec["type"])
        half_height = (maximum[2] - minimum[2]) * float(spec["scale"][2]) / 2
        point[:, 2] += max(0.0, support_clearance - half_height)
    return point


def _grasp_with_contact(env, app, action, task, *, support_clearance=0.0,
                        contact_forces=None, quaternion=None, max_close_command_step=2.0,
                        min_force_n=0.0):
    """Follow the live object center and hold the command at the required bilateral load."""
    import math
    import torch
    from benchmark.backends.gsmini.sensors import pad_centers_world
    from benchmark.backends.gsmini.workspace import grasp_poses

    controller = _make_pose_controller(env)
    closing_steps = 0
    contact_steps = 0
    closing = False
    previous_center = None
    velocity = torch.zeros_like(env.scene["object"].data.root_pos_w)
    required = math.ceil(0.5 / env.step_dt)
    close_step = min(2.0 / required, max_close_command_step)
    for _ in range(math.ceil(8.0 / env.step_dt)):
        center = _grasp_point(env, task, support_clearance=support_clearance)
        midpoint = torch.stack(pad_centers_world(env)).mean(dim=0)
        center = _align_grasp_point_to_pads(env, center, midpoint)
        tcp = env.scene["ee_frame"].data.target_pos_w[:, 0]
        if torch.linalg.vector_norm(tcp - center, dim=-1).max() <= 0.001:
            closing = True
        if closing and contact_steps == 0:
            action[:, -1] = (action[:, -1] - close_step).clamp(min=-1.0)
        if previous_center is not None:
            velocity = 0.5 * velocity + 0.5 * (center - previous_center) / env.step_dt
        previous_center = center
        target = center.clone()
        target[:, :2] += 0.1 * velocity[:, :2]
        target[:, 2] = torch.maximum(center[:, 2], tcp[:, 2] - 0.005)
        _servo_hand_pose(env, app, controller, action, grasp_poses(env, target, quaternion=quaternion))
        if closing:
            closing_steps += 1
            if contact_forces is not None:
                forces = contact_forces()
                contact_steps = contact_steps + 1 if _has_candidate_contact(forces, min_force_n) else 0
            if closing_steps >= required and (contact_forces is None or contact_steps >= 2):
                return
    if contact_forces is not None:
        _verify_candidate_contact(contact_forces(), min_force_n=min_force_n)
    failure = GoalNotReached if min_force_n > 0.0 else RuntimeError
    raise failure(
        "Could not establish stable contact during physical grasp: "
        f"center={center.tolist()}, tcp={tcp.tolist()}, closing_steps={closing_steps}"
    )


def run(app, seed: int, output: Path, task_id: int, *,
        session: GSminiCollectionSession | None = None):
    from benchmark.expert import tabletop

    task = get_task("tac_recog", task_id)
    if is_tabletop_task(task):
        return tabletop.run(app, seed, output, task, suite="tac_recog", session=session)
    import math
    from curobo.types import Pose
    from benchmark.backends.gsmini.execution import execute_trajectory, hold, plan_grasp, settle_object, verify_grasp
    from benchmark.backends.gsmini.workspace import read_collision_world, update_collision_world

    goal = recognition_goal(task)
    object_name = goal["ref_obj"]
    target_name = goal["target"]
    other_names = tuple(name for name in task["objects"] if name != object_name)
    # Tilt around the finger closing axis so the elbow clears the lowest tray slots.
    half_tilt = math.radians({2: 30, 3: 20, 5: 20, 6: 30}.get(task_id, 0)) / 2
    grasp_quaternion = (0.0, math.cos(half_tilt), 0.0, -math.sin(half_tilt))

    with ExitStack() as resources:
        fresh = session is None or session.env is None
        env = tabletop.make_tabletop_recording_env(_make_env_cfg(seed, task)) if fresh else session.env
        env.compact_trajectory = True
        env.motion_tracking_wait_s = 1.0
        # Fuse search transfers hand control to another planned move or to the
        # precise contact servo; avoid settling every airborne hop to contact accuracy.
        env.motion_tracking_tolerance_rad = 0.02 if task_id == 5 else 0.005
        env.motion_free_settle_s = 0.0
        env.motion_insertion_tracking_tolerance_rad = 0.005 if task_id in (0, 1, 3, 5) else 0.10
        if fresh:
            initialize_task_environment(session.resources if session is not None else resources,
                                       env, seed, task=task)
            if session is not None:
                session.env = env
        else:
            session.reset(seed)
        action, _ = prepare_tabletop_episode(env, app, task, seed)

        obstacles = ("Table", *other_names)
        world = read_collision_world(env, obstacles)
        object_world = read_collision_world(env, (*obstacles, object_name))
        planner_options = ({"trajectory_knots": 8 if task_id == 0 else 6}
                           if task_id in (0, 5) else {})
        planner = resources.enter_context(collection_motion_planner(
            env, seed, world, object_world, session=session, **planner_options))

        _start_episode(resources, env, output, "tac_recog", seed, {
            "search_policy": "independent seeded candidate permutation without replacement",
            "search_phases": {"0": "approach", "1": "contact", "2": "release",
                              "3": "accepted", "4": "transfer"},
            "search_compare_all": task_id == 0,
            "expert_target_source": (
                "measured gripper width comparison" if task_id == 0 else
                "post-contact task metadata teacher; not tactile-only recognition"),
        }, task=task)

        candidates = _candidate_names(task)
        # Define slots by physical position before drawing the search permutation.
        def slot_position(name):
            with _candidate_binding(env, name, object_name):
                probe_task = dict(task, obj_of_interest=[name])
                return tuple(round(value, 3) for value in
                             _grasp_point(env, probe_task)[0, :2].tolist())

        slots = sorted(candidates, key=slot_position)
        order = _search_order(len(slots), seed)
        candidate_forces = _configure_search_recording(env, candidates, slots)
        attempts = ExitStack()
        resources.callback(attempts.close)
        grasp = None

        def probe(slot):
            nonlocal grasp
            name = slots[slot]
            attempts.enter_context(_candidate_binding(env, name, object_name))
            probe_task = dict(task, obj_of_interest=[name])
            env.search_slot, env.search_phase, env.search_match = slot, 0, -1
            env.grasp_center_local = None
            action[:, -1] = 1.0
            obstacle_names = tuple(n for n in task["objects"] if n != name)
            update_collision_world(planner, read_collision_world(env, ("Table", *obstacle_names)))
            center = _grasp_point(env, probe_task, support_clearance=(
                0.017 if task_id in (0, 2, 5, 6) else 0.0))
            grasp = plan_grasp(env, planner, grasp_position=center, lift_offset=-0.12,
                               approach_offset=-0.05 if task_id == 5 else -0.10,
                               grasp_quaternion=grasp_quaternion)
            execute_trajectory(env, app, grasp, "approach", action,
                               settle_seconds=0.0,
                               tracking_wait_s=1.0,
                               max_tracking_error=0.02 if task_id == 5 else 0.005)
            env.search_phase = 1
            if task["objects"][name]["type"].startswith("ball_class_"):
                _grasp_with_contact(env, app, action, probe_task,
                              contact_forces=lambda: candidate_forces(slot))
            else:
                execute_trajectory(env, app, grasp, "grasp", action,
                                   settle_seconds=0.0,
                                   tracking_wait_s=1.0,
                                   # Fuse contact servo below still requires TCP
                                   # alignment and fresh bilateral target contact.
                                   max_tracking_error=0.005 if task_id == 5 else 0.0005)
                if task_id in (0, 2, 3, 5, 6):
                    _grasp_with_contact(env, app, action, probe_task, support_clearance=0.017,
                                        contact_forces=lambda: candidate_forces(slot),
                                        quaternion=(env.scene["ee_frame"].data.target_quat_w[:, 0].clone()
                                                    if half_tilt else None))
                else:
                    action[:, -1] = -1.0
                    hold(env, app, action, 0.5)
            if task_id == 5:
                _hold_fuse(env, app, planner, action)
            for _ in range(math.ceil(0.5 / env.step_dt) if task_id in (1, 4) else 2):
                hold(env, app, action, env.step_dt)
                forces = candidate_forces(slot)
                try:
                    _verify_candidate_contact(forces)
                except RuntimeError as error:
                    raise RuntimeError(
                        f"{error}; slot={slot}, opening={_gripper_opening(env).tolist()}, "
                        f"center={_grasp_point(env, probe_task).tolist()}, "
                        f"tcp={env.scene['ee_frame'].data.target_pos_w[:, 0].tolist()}"
                    ) from error
            if task_id == 0:
                width = float(_gripper_opening(env)[0])
                print(f"[SEARCH] slot={slot}, bilateral contact, width={width:.5f}m", flush=True)
                return width
            # Post-contact teacher supervision; this is not a tactile classifier.
            matched = name == object_name
            env.search_match = int(matched)
            env.search_phase = 3 if matched else 2
            hold(env, app, action, env.step_dt)
            print(f"[SEARCH] slot={slot}, bilateral contact, match={matched}", flush=True)
            return matched

        # Keep the small-cap search's release dwell before the next contact probe.
        release = partial(_release_search_candidate, env, app, planner, action, attempts,
                          wait_open=task_id != 7, retreat_height=0.05 if task_id == 5 else 0.12)

        if task_id == 0:
            selected = _search_by_score(order, probe, release)
            env.search_match = 1
        else:
            selected = _search_until_match(order, probe, release)
        verification_task = task
        object_name = slots[selected]
        object_type = task["objects"][object_name]["type"]
        other_names = tuple(name for name in task["objects"] if name != object_name)
        task = dict(task, obj_of_interest=[object_name])
        env.search_phase = 3
        if object_type.startswith("ball_class_"):
            _grasp_with_contact(env, app, action, task)
        object_data = env.scene["object"].data
        center_local = geometry._object_center_local(env, task)
        center_local_batch = center_local.expand_as(object_data.root_pos_w)
        if object_type == "ball_class_golf":
            env.grasp_center_local = center_local_batch
        source_height = Pose(object_data.root_pos_w, object_data.root_quat_w).transform_points(
            center_local_batch)[:, 2]
        env.grasp_reference = _tcp_object_pose(env)
        if object_type == "ball_class_golf":
            lift = env.scene["ee_frame"].data.target_pos_w[:, 0].clone()
            lift[:, 2] += 0.12
            _move(env, app, planner, action, lift, "lift", allow_gripper_contact=True)
        else:
            execute_trajectory(env, app, grasp, "lift", action,
                               settle_seconds=0.0,
                               tracking_wait_s=1.0,
                               max_tracking_error=0.005)
        verify_grasp(env, app, action, source_height,
                     min_height=0.04,
                     max_distance=0.04 if object_type == "ball_class_golf" else 0.10,
                     min_opening=0.01, object_center_local=center_local,
                     seconds=env.step_dt)

        env.search_phase = 4
        _attach_payload_for_planning(
            env, planner, other_names, read_collision_world, object_name,
        )
        destination = _placement_pose(env, task, goal)
        above = destination.position.clone()
        above[:, 2] += 0.10
        _move_object_pose(env, app, planner, action,
                          Pose(above, destination.quaternion), "transfer")

        final_obstacles = (other_names if goal["relationship"] == "retrieved_from"
                           else tuple(name for name in other_names if name != target_name))
        update_collision_world(planner, read_collision_world(env, ("Table", *final_obstacles)))
        if task_id == 3:
            # Keep the housing above the cup rim; the released cap falls inside.
            _, rim = geometry._collision_z_bounds(env, target_name)
            tcp = destination.multiply(env.grasp_reference.inverse())
            destination.position[:, 2] += (rim + 0.03 - tcp.position[:, 2]).clamp_min(0.0)
        _move_object_pose(
            env, app, planner, action, destination, "insertion",
            settle_seconds=(0.0 if task_id in (0, 1, 3, 4, 5, 7) else
                            0.2 if task_id in (2, 6)
                            else None),
        )
        release_position = (Pose(object_data.root_pos_w, object_data.root_quat_w).transform_points(
            center_local_batch) if object_type == "ball_class_golf" else
            object_data.root_pos_w.clone())
        env.grasp_reference = None
        env.grasp_center_local = None
        _open_gripper(env, app, action, require_fully_open=False)
        env.expert_success_monitor = TaskSuccessMonitor(
            env, verification_task, suite="tac_recog")
        update_collision_world(planner, read_collision_world(env, ("Table", *other_names, object_name)))
        planner.attachment_manager.detach()
        tcp = env.scene["ee_frame"].data
        retreat = tcp.target_pos_w[:, 0].clone()
        retreat[:, 2] += 0.10
        _move(env, app, planner, action, retreat, "retreat",
              quaternion=tcp.target_quat_w[0, 0].tolist(),
              allow_gripper_contact=True)
        settle_object(env, app, action,
                      max_seconds=(30.0 if goal["relationship"] == "in" else
                                   15.0 if (object_type == "ball_class_golf"
                                            or object_type.startswith("blind_fuse_")) else 4.0),
                      max_angular_speed=0.15 if object_type == "ball_class_golf" else 0.1,
                      max_displacement=0.20,
                      # An "on" placement may touch its support before opening.
                      require_drop=(goal["relationship"] != "in"
                                    and goal["relationship"] != "on"),
                      initial_position=release_position,
                      object_center_local=center_local if object_type == "ball_class_golf" else None)
        attempts.close()
        verify_task_success(env, app, action, verification_task,
                            suite="tac_recog", max_wait_seconds=30.0)
        print(f"[SUCCESS] Saved {output}", flush=True)

"""Authoritative task success checks shared by expert collection and policy rollout.

These checks only read simulated state. Task geometry, robot drives, contact
materials and sensor requirements remain owned by the existing environments.
"""

from __future__ import annotations

from copy import deepcopy
import math

import numpy as np

from benchmark.catalog import candidate_names, is_extra_scene, is_recognition_task, is_tabletop_task, recognition_goal
from benchmark.backends.gsmini.motion import _rotation_pose

SUCCESS_FORMAT = "tacmind.task-goals"
MAX_INSERTION_TILT_RAD = 0.17
MAX_LINEAR_SPEED_M_S = 0.01
MAX_ANGULAR_SPEED_RAD_S = 0.1
PEG_MAX_AXIAL_ERROR_M = 0.003
# The tactile bulb first rests on the thread about 6 mm above its seated goal.
THREAD_ENTRY_ABOVE_GOAL_M = 0.0062
MIN_THREAD_TURN_RAD = 1.8
# Both bodies use a contact-generation band of at most 0.5 mm in these placements.
BLIND_SUPPORT_TOLERANCE_M = 0.001
BLIND_FLOOR_TOLERANCE_M = 0.003


class PreLiftHeightReference:
    """Observe a confirmed target grasp and freeze its height when lifting starts.

    Inputs are measured target-center/TCP world positions and target-filtered
    normal contact on both pads. ``step`` is the consecutive control-step index,
    not a physics-substep counter. No Expert phase or action is required.
    """

    def __init__(self):
        self.height_m = None
        self._last_step = None
        self._contacts = 0
        self._candidate = None

    @staticmethod
    def _rises(current, previous):
        # Permit float32 transform roundoff, without a physical distance gate.
        ulp = float(np.spacing(np.float32(max(abs(current), abs(previous)))))
        return current - previous > 16 * ulp

    def update(self, center_w, tcp_w, target_normal_forces_N, *, step):
        center = np.asarray(center_w, dtype=float)
        tcp = np.asarray(tcp_w, dtype=float)
        forces = np.asarray(target_normal_forces_N, dtype=float)
        if (center.shape != (3,) or tcp.shape != (3,) or forces.shape != (2,)
                or not all(np.isfinite(value).all() for value in (center, tcp, forces))
                or np.any(forces < 0)
                or np.any(np.abs(np.r_[center, tcp]) > np.finfo(np.float32).max)):
            raise ValueError('Pre-lift reference requires finite positions and nonnegative pad forces')
        if (isinstance(step, (bool, np.bool_)) or not isinstance(step, (int, np.integer))
                or step < 0 or self._last_step is not None and step < self._last_step):
            raise ValueError('Pre-lift reference requires an ordered control-step index')
        if step == self._last_step:
            return self.height_m
        if self._last_step is not None and step != self._last_step + 1:
            self._contacts, self._candidate = 0, None
        self._last_step = int(step)
        if self.height_m is not None:
            return self.height_m

        if self._candidate is not None:
            previous_center, previous_tcp = self._candidate
            if self._rises(center[2], previous_center) and self._rises(tcp[2], previous_tcp):
                self.height_m = previous_center
                return self.height_m
        self._contacts = self._contacts + 1 if np.all(forces > 0) else 0
        self._candidate = ((float(center[2]), float(tcp[2]))
                           if self._contacts >= 2 else None)
        return None


class GoalNotReached(RuntimeError):
    """A physical episode did not meet a task or collection requirement."""


class EngagedThreadRotation:
    """Net signed bulb rotation in one socket over consecutive engaged samples."""

    def __init__(self):
        self.step = self.target = self.phase = None
        self.yaw = 0.0

    def observe(self, step, bulb, socket, *, target, radial_limit, z_range, min_alignment):
        import torch
        from curobo.types import Pose

        if step == self.step:
            return self.yaw
        for body in (bulb, socket):
            if (not torch.isfinite(body.root_pos_w).all() or not torch.isfinite(body.root_quat_w).all()
                    or (torch.linalg.vector_norm(body.root_quat_w, dim=-1) < 1e-7).any()):
                raise RuntimeError("Invalid bulb or socket pose during thread measurement")
        relative = Pose(socket.root_pos_w, socket.root_quat_w).inverse().multiply(
            Pose(bulb.root_pos_w, bulb.root_quat_w))
        x, y, z = relative.position[0].tolist()
        qw, qx, qy, qz = relative.quaternion[0].tolist()
        norm_sq = qw*qw + qx*qx + qy*qy + qz*qz
        axis_cos = 1.0 - 2.0 * (qx*qx + qy*qy) / norm_sq
        engaged = (math.hypot(x, y) <= radial_limit and z_range[0] <= z <= z_range[1]
                   and axis_cos >= min_alignment)
        phase = 2.0 * math.atan2(qz, qw) if engaged else None
        if (engaged and self.phase is not None and self.target == target
                and step == self.step + 1):
            self.yaw += math.remainder(phase - self.phase, math.tau)
        else:
            self.yaw = 0.0
        self.step, self.target, self.phase = step, target if engaged else None, phase
        return self.yaw


def _hdmi_limits(scale):
    return {"min_insertion_depth_m": 0.002 * scale, "max_penetration_m": 0.001 * scale}


def _tube_depth_limits(goal_offset, bore_axis, fixture_scale, max_outward):
    # The tube body's origin is its tip. This is the deepest point of the
    # test_tube_hole_slot collision mesh in the fixture's local frame.
    floor = np.array([0.039521, 0.0, 0.032647]) * fixture_scale
    floor_offset = np.dot(floor - goal_offset, bore_axis) / np.linalg.norm(bore_axis)
    # The two 512-cell SDF grids span 100 and 130 mm. Their combined voxel widths round up to 0.5 mm.
    tolerance = 0.0005 * np.max(fixture_scale)
    return {"min_outward_offset_m": float(floor_offset - tolerance), "max_outward_offset_m": max_outward}


def thread_turn_reached(yaw, minimum):
    """Clockwise rotation has negative yaw in the socket frame."""
    return yaw is not None and math.isfinite(yaw) and -yaw >= minimum


def target_is_released(target_normal_forces_N) -> bool:
    """Require zero measured gripper contact on the target, without a force gate."""
    forces = np.asarray(target_normal_forces_N, dtype=float)
    if not forces.size or not np.isfinite(forces).all() or np.any(forces < 0):
        raise ValueError("Target release requires finite nonnegative target contact forces")
    return bool(np.all(forces == 0))


def _target_contact_loads(env, task, parts):
    import torch

    if is_recognition_task(task) or task.get("episode_config", {}).get("expert_family") == "tactile_sorting":
        target_index = candidate_names(task).index(task["obj_of_interest"][0])
    else:
        # Dynamic contact sensors filter the single payload body.
        target_index = 0
    loads = []
    for side in ("left", "right"):
        magnitudes = []
        for part in parts:
            values = env.scene[f"gsmini_{side}_{part}"].data.force_matrix_w
            if (values.ndim != 4 or values.shape[0] != 1 or values.shape[-1] != 3
                    or target_index >= values.shape[2]):
                raise RuntimeError("GSmini target contact requires target-filtered pad forces")
            # Separate body/pad norms prevent opposing contact vectors from canceling.
            magnitudes.append(values[0, :, target_index, :].double().norm(dim=-1))
        loads.append(torch.cat(magnitudes).sum())
    forces = torch.stack(loads).detach().cpu().numpy()
    if not np.isfinite(forces).all():
        raise ValueError("Target contact requires finite pad forces")
    return forces


def _gsmini_target_released(env, task: dict) -> bool:
    return target_is_released(_target_contact_loads(env, task, ("contact", "case_contact")))


def minimum_retrieval_distance(goal):
    """Read the extraction distance from a current or recorded goal."""
    if "min_retrieval_distance_m" in goal:
        return goal["min_retrieval_distance_m"]
    return goal["distance_range"][0]


def _describe_retrieval(contract, goal, scale):
    goal["min_retrieval_distance_m"] = minimum_retrieval_distance(goal)
    goal.pop("distance_range", None)
    contract.update(retrieval_support=["gripper", "tabletop"], pose_window_s=0.5,
                    max_position_drift_m=0.005, max_orientation_drift_rad=None,
                    tabletop_tolerance_m=BLIND_FLOOR_TOLERANCE_M * scale)


def success_contract(task: dict, *, suite: str) -> dict:
    """Describe the same task-specific geometry and persistence for every caller."""
    if suite == "tac_extra" and (is_extra_scene(task) or not is_tabletop_task(task)):
        from benchmark.tasks.extra.environment import extra_success_contract

        return extra_success_contract(task)
    contract = {"format": SUCCESS_FORMAT, "suite": suite,
                "task_id": task["task_id"], "backend": "gsmini",
                "pose_window_s": 0.0, "stable_steps": 1}
    scale = task.get("_eval_object_scale", 1.0)
    if suite == "tac_dynamic":
        from benchmark.tasks.dynamic.scene import dynamic_goal_quaternion

        episode = task["episode_config"]
        goal = {key: deepcopy(episode[key]) for key in (
            "bore_axis_local", "goal_offset_in_fixture_m", "success_axis_alignment",
            "object_family", "release_after_insert")}
        goal.update(expected_object_local_quat_wxyz=dynamic_goal_quaternion(task),
                    success_radial_tolerance_m=float(episode["success_radial_tolerance_m"]),
                    require_full_orientation=episode["object_family"] in {"power_plug", "usb", "key", "hdmi"},
                    require_thread_rotation=episode["object_family"] == "bulb")
        axial_range = episode["success_axial_range_m"]
        if goal["object_family"] == "tube":
            goal.update(_tube_depth_limits(goal["goal_offset_in_fixture_m"], goal["bore_axis_local"],
                                           episode["fixture_scale"], axial_range[1]))
        elif goal["object_family"] == "hdmi":
            goal.update(_hdmi_limits(scale))
        else:
            goal["success_axial_range_m"] = list(axial_range)
        if goal["require_thread_rotation"]:
            z = goal["goal_offset_in_fixture_m"][2]
            goal.update(min_thread_yaw_rad=episode["min_thread_yaw_rad"],
                        thread_engage_xy_m=goal["success_radial_tolerance_m"],
                        thread_engage_z_m=[z + axial_range[0], z + THREAD_ENTRY_ABOVE_GOAL_M * scale])
        contract.update(frame="fixture", stable_steps=int(episode["success_stable_steps"]), goal=goal)
        return contract
    if is_recognition_task(task):
        keys = ("relationship", "ref_obj", "target", "ref_local_offset", "xy_threshold", "distance_range",
                "min_retrieval_distance_m", "require_released")
        contract.update(frame="world", goals=[{key: deepcopy(goal[key]) for key in keys if key in goal}
                                              for goal in task["goals"]], pose_window_s=0.5,
                        max_position_drift_m=0.005, max_orientation_drift_rad=0.10,
                        support_tolerance_m=BLIND_SUPPORT_TOLERANCE_M * scale,
                        floor_tolerance_m=BLIND_FLOOR_TOLERANCE_M * scale)
        selected = recognition_goal(task, goals=contract["goals"])
        if selected["relationship"] == "retrieved_from":
            _describe_retrieval(contract, selected, scale)
            contract["retrieval_exit"] = "payload clears source lip or sides"
        if (selected["relationship"] in {"in", "retrieved_from"}
                and task["objects"][selected["ref_obj"]]["type"] == "ball_class_golf"):
            contract.update(stability_reference="object_center", max_orientation_drift_rad=None)
        return contract
    goal = task["goals"][0]
    relation = goal["relationship"]
    if relation in {"retrieved_from", "lifted_from"}:
        contract.update(frame="world", goal=deepcopy(goal))
        if relation == "retrieved_from":
            _describe_retrieval(contract, contract["goal"], scale)
            contract["require_stability_while_held"] = False
        else:
            contract.update(max_grasp_distance_m=0.04, min_finger_joint_sum_m=0.001,
                            require_two_pad_contact=True)
        return contract
    family = task.get("episode_config", {}).get("expert_family")
    tight_window = family in {"tactile_reorientation", "tactile_insertion", "tactile_threading"}
    pose_window = "insertion_entry_local" in goal or family in {"key", "hdmi"} or tight_window
    # Tabletop success uses geometry and stability; Panda grasps do not require gel contact.
    geometry_keys = ("relationship", "ref_obj", "target", "target_local_offset", "xy_threshold",
                     "height_threshold", "expected_object_local_quat", "insertion_entry_local",
                     "min_thread_yaw_rad", "alignment_axis", "axis_alignment_threshold")
    geometry = {key: deepcopy(goal[key]) for key in geometry_keys if key in goal}
    if family == "tube":
        from scipy.spatial.transform import Rotation

        axis = Rotation.from_quat(goal["expected_object_local_quat"], scalar_first=True).apply([0., 0., 1.])
        fixture_scale = task["objects"][goal["target"]]["scale"]
        geometry.update(_tube_depth_limits(goal["target_local_offset"], axis, fixture_scale,
                                           geometry.pop("height_threshold")), require_full_orientation=False)
    elif family == "gear":
        geometry["require_full_orientation"] = False
    elif family == "hdmi":
        del geometry["height_threshold"]
        geometry.update(_hdmi_limits(scale))
    elif family == "tactile_threading":
        z = goal["target_local_offset"][2]
        tolerance = geometry.pop("height_threshold")
        seat_range = list(goal.get("height_range", (-tolerance, tolerance)))
        geometry.update(height_range=seat_range, thread_engage_xy_m=goal["thread_engage_xy_threshold"] * scale,
                        thread_engage_z_m=[z + seat_range[0], z + THREAD_ENTRY_ABOVE_GOAL_M * scale])
    elif family == "tactile_reorientation":
        geometry.update(half_turn_symmetry=True,
                        height_threshold=min(goal["height_threshold"], PEG_MAX_AXIAL_ERROR_M * scale))
    contract.update(frame="target", goal=geometry, check_velocity=not pose_window,
                    min_hand_gap_m=None if family == "tube" else 0.06,
                    max_tilt_rad=MAX_INSERTION_TILT_RAD, max_linear_speed_m_s=MAX_LINEAR_SPEED_M_S,
                    max_angular_speed_rad_s=MAX_ANGULAR_SPEED_RAD_S, require_two_pad_contact=False)
    if pose_window:
        contract.update(pose_window_s=0.5, max_position_drift_m=0.002 if tight_window else 0.005,
                        max_orientation_drift_rad=0.02 if tight_window else 0.10)
    return contract


def _task_object_goal(env, task: dict, target_name: str):
    from curobo.types import Pose

    target = env.scene[target_name].data
    goal = task["goals"][0]
    quaternion = goal.get("expected_object_local_quat", (1., 0., 0., 0.))
    local = Pose(target.root_pos_w.new_tensor([goal["target_local_offset"]]),
                 target.root_quat_w.new_tensor([quaternion]))
    return Pose(target.root_pos_w, target.root_quat_w).multiply(local)


def _rotated_axis(quaternion, local_axis=(0.0, 0.0, 1.0)):
    """Express an object-local axis in the quaternion's reference frame."""
    axis = quaternion.new_tensor(local_axis).reshape(1, 3)
    return _rotation_pose(quaternion).transform_points(axis)


def _orientation_distance(pose, reference, *, axis_only, half_turn=False):
    if not axis_only:
        error = pose.angular_distance(reference)
        if half_turn:
            flip = reference.quaternion.new_tensor([[0., 0., 0., 1.]])
            equivalent = _rotation_pose(reference.quaternion).multiply(_rotation_pose(flip))
            error = error.minimum(pose.angular_distance(equivalent))
        return error
    import torch

    actual = _rotated_axis(pose.quaternion)
    desired = _rotated_axis(reference.quaternion)
    sine = torch.linalg.vector_norm(torch.linalg.cross(actual, desired, dim=-1), dim=-1)
    cosine = (actual * desired).sum(dim=-1)
    return torch.atan2(sine, cosine)


def _insertion_errors(goal: dict, desired_pose, displacement, *, signed_axial=False, target_axis=False):
    """Measure bore-frame errors, optionally keeping the outward axial sign."""
    import torch

    if target_axis or "insertion_entry_local" in goal:
        axis = _rotated_axis(desired_pose.quaternion)[0]
        axial = torch.dot(displacement, axis)
        radial = torch.linalg.vector_norm(displacement - axial * axis)
    else:
        radial, axial = torch.linalg.vector_norm(displacement[:2]), displacement[2]
    return radial, (axial if signed_axial else axial.abs())


def _verify_insertion(env, task: dict, target_name: str, *, contract, thread_yaw_rad):
    import torch
    from curobo.types import Pose

    connector = env.scene["object"].data
    target = env.scene[target_name].data
    tcp = env.scene["ee_frame"].data.target_pos_w
    if not all(torch.isfinite(value).all() for value in
               (connector.root_pos_w, connector.root_quat_w, connector.root_vel_w,
                target.root_pos_w, target.root_quat_w, tcp)):
        raise RuntimeError("Insertion unverified: non-finite scene state")
    if any((torch.linalg.vector_norm(q, dim=-1) <= 1e-7).any()
           for q in (connector.root_quat_w, target.root_quat_w)):
        raise RuntimeError("Insertion unverified: zero quaternion")
    goal = contract["goal"]
    desired = _task_object_goal(env, task, target_name)
    displacement = connector.root_pos_w[0] - desired.position[0]
    measure_in_target_frame = task["episode_config"]["expert_family"] in {
        "gear", "hdmi", "tactile_reorientation", "tactile_threading"}
    radial_error, signed_axial = _insertion_errors(goal, desired, displacement,
                                                  signed_axial=True, target_axis=measure_in_target_frame)
    xy, outward = radial_error.item(), signed_axial.item()
    dz = abs(outward)
    if "max_outward_offset_m" in goal:
        depth_miss = not goal["min_outward_offset_m"] <= outward <= goal["max_outward_offset_m"]
    elif "height_range" in goal:
        low, high = goal["height_range"]
        depth_miss = not low < outward < high
    elif "min_insertion_depth_m" in goal:
        depth_miss = False  # Measured against the live socket colliders below.
    else:
        depth_miss = dz >= goal["height_threshold"]
    speed = torch.linalg.vector_norm(connector.root_vel_w[0, :3]).item()
    angular_velocity = connector.root_vel_w[0, 3:]
    axis_only = not goal.get("require_full_orientation", True)
    if axis_only and contract["check_velocity"]:
        axis = _rotated_axis(connector.root_quat_w)[0].to(angular_velocity)
        angular_velocity = angular_velocity - torch.dot(angular_velocity, axis) * axis
    angular_speed = torch.linalg.vector_norm(angular_velocity).item()
    if goal.get("min_thread_yaw_rad"):
        connector_axis = _rotated_axis(connector.root_quat_w, goal["alignment_axis"])
        target_axis = _rotated_axis(target.root_quat_w, goal["alignment_axis"])
        aligned = torch.dot(connector_axis[0], target_axis[0]).item()
        if (aligned < goal["axis_alignment_threshold"]
                or not thread_turn_reached(thread_yaw_rad, goal["min_thread_yaw_rad"])):
            raise GoalNotReached(
                f"Insertion unverified: engaged thread yaw={thread_yaw_rad}rad, "
                f"axis={aligned:.3f}")
        tilt = 0.0  # The socket-axis threshold above accounts for bulb tilt.
    else:
        tilt = _orientation_distance(Pose(quaternion=connector.root_quat_w), desired,
                                     axis_only=axis_only, half_turn=goal.get("half_turn_symmetry", False)).item()
    hand_gap = torch.linalg.vector_norm(tcp[0, 0] - connector.root_pos_w[0]).item()
    if (not all(math.isfinite(value) for value in (xy, dz, speed, angular_speed, tilt, hand_gap))
            or xy >= goal["xy_threshold"] or depth_miss
            or (contract["check_velocity"] and (speed >= contract["max_linear_speed_m_s"]
                                               or angular_speed >= contract["max_angular_speed_rad_s"]))
            or tilt >= contract["max_tilt_rad"]
            or (contract["min_hand_gap_m"] is not None and hand_gap <= contract["min_hand_gap_m"])):
        joint_velocity = env.scene["robot"].data.joint_vel
        depth_detail = (f", outward_offset={outward:.4f}m"
                        if "max_outward_offset_m" in goal or "height_range" in goal else "")
        raise GoalNotReached(
            f"Insertion unverified: xy={xy:.4f}m, dz={dz:.4f}m, "
            f"xyz={displacement.tolist()}, "
            f"tilt={tilt:.3f}rad, speed={speed:.4f}m/s, "
            f"linear={connector.root_vel_w[0, :3].tolist()}, "
            f"angular={connector.root_vel_w[0, 3:].tolist()}, "
            f"joint_speed={torch.linalg.vector_norm(joint_velocity[0]).item():.4f}rad/s, "
            f"hand gap={hand_gap:.3f}m{depth_detail}")
    result = {"xy_error_m": xy, "axial_error_m": dz}
    if "height_range" in goal:
        result["outward_axial_offset_m"] = outward
    if "min_insertion_depth_m" in goal:
        from benchmark.tasks.dynamic.scene import _verify_target_insertion
        result["target_insertion"] = _verify_target_insertion(env, target_name, goal)
    if axis_only:
        result.update(outward_axial_offset_m=outward, axis_angle_rad=tilt, hand_gap_m=hand_gap)
    return result


def _verify_retrieval(env, task, goal, center, contract):
    """Accept a target carried out of its source or resting on the actual table."""
    import torch
    from benchmark.backends.gsmini.geometry import _object_bottom_offset, retrieval_clearances, tabletop_height

    target = env.scene[goal["target"]].data.root_pos_w[0]
    distance = torch.linalg.vector_norm(center - target).item()
    if not math.isfinite(distance):
        raise RuntimeError("Retrieval target received an invalid scene position")
    minimum = minimum_retrieval_distance(goal)
    if distance < minimum:
        raise GoalNotReached(f"Target is {distance:.4f}m from its source, below {minimum:.4f}m")
    result = {"success": True, "retrieval_distance_m": distance}
    if "retrieval_exit" in contract:
        above, beside = retrieval_clearances(env, task, goal)
        if max(above, beside) <= 0:
            raise GoalNotReached(f"Target still intersects its source opening: "
                                 f"lip clearance={above:.4f}m, side clearance={beside:.4f}m")
        result.update(source_lip_clearance_m=above, source_side_clearance_m=beside)
    pads = _target_contact_loads(env, task, ("contact",))
    if np.all(pads > 0):
        support = "gripper"
    else:
        if np.any(pads > 0) or np.any(_target_contact_loads(env, task, ("case_contact",)) > 0):
            raise GoalNotReached("Retrieval target is neither held by both pads nor released")
        height = tabletop_height(center.tolist())
        bottom = (env.scene["object"].data.root_pos_w[0, 2] + _object_bottom_offset(env, task)[0]).item()
        tolerance = contract.get("tabletop_tolerance_m", BLIND_FLOOR_TOLERANCE_M * task.get("_eval_object_scale", 1.0))
        if height is None or not abs(bottom - height) <= tolerance:
            raise GoalNotReached(f"Released target lacks tabletop support: bottom={bottom:.4f}m, "
                                 f"tabletop={height}, tolerance={tolerance:.4f}m")
        support = "tabletop"
    result["retrieval_support"] = support
    return result


def _world_object_center(obj, local_center):
    from curobo.types import Pose

    return Pose(obj.root_pos_w, obj.root_quat_w).transform_points(local_center)


def _verify_goal(env, task: dict, goal: dict, contract) -> dict:
    import torch
    from benchmark.backends.gsmini.geometry import (
        _collision_z_bounds, _object_bottom_offset, _object_center_local, placement_support_gap,
    )

    result = {"success": True}
    support_bounds = {}
    for condition in task["goals"]:
        name, target, relation = condition["ref_obj"], condition["target"], condition["relationship"]
        selected = name == goal["ref_obj"]
        obj = env.scene["object" if selected else name].data
        target_position = env.scene[target].data.root_pos_w[0]
        if (not all(torch.isfinite(value).all() for value in (obj.root_pos_w, obj.root_quat_w, target_position))
                or (torch.linalg.vector_norm(obj.root_quat_w, dim=-1) <= 1e-7).any()):
            raise RuntimeError(f"Recog goal {relation} for {name} received an invalid scene pose")
        if relation == "retrieved_from" and not selected:
            low, high = condition["distance_range"]
            if not low <= torch.linalg.vector_norm(obj.root_pos_w[0] - target_position).item() <= high:
                raise GoalNotReached(f"Decoy {name} left its source region")
            continue
        local = _object_center_local(env, task, condition.get("ref_local_offset"), object_name=name)
        center = _world_object_center(obj, local.expand_as(obj.root_pos_w))[0]
        if relation == "retrieved_from":
            result = _verify_retrieval(env, task, condition, center, contract)
            result["distance_error_m"] = result["retrieval_distance_m"]
            continue
        if relation not in {"on", "in", "not_on", "not_in"}:
            raise ValueError(f"Unsupported Recog relationship: {relation}")
        distance = torch.linalg.vector_norm(center[:2] - target_position[:2]).item()
        placed = distance <= condition["xy_threshold"]
        is_surface = relation in {"on", "not_on"}
        if placed and is_surface:
            tolerance = contract["support_tolerance_m"]
            gap = placement_support_gap(task, name, obj, target, env.scene[target].data, tolerance)
            placed = abs(gap) <= tolerance
            if selected:
                result["support_gap_m"] = gap
        elif placed:
            if target not in support_bounds:
                support_bounds[target] = _collision_z_bounds(env, target)
            floor, top = support_bounds[target]
            bottom = (obj.root_pos_w[0, 2] + _object_bottom_offset(env, task, object_name=name)[0]).item()
            placed = bottom >= floor - contract["floor_tolerance_m"] and center[2].item() <= top
            if selected:
                result["center_below_rim_m"] = top - center[2].item()
        if placed != (relation in {"on", "in"}):
            raise GoalNotReached(f"Recog goal {relation} failed for {name}: distance={distance:.4f}m, "
                                 f"target={target}, threshold={condition['xy_threshold']}")
        if selected:
            result["distance_error_m"] = distance
    return result


def _dynamic_success(env, goal: dict, *, thread_yaw_rad=None) -> dict:
    import torch
    from curobo.types import Pose
    obj = env.scene["object"].data
    fixture = env.scene["fixture"].data
    poses = (obj.root_pos_w, obj.root_quat_w, fixture.root_pos_w, fixture.root_quat_w)
    if (not all(torch.isfinite(value).all() for value in poses)
            or any((torch.linalg.vector_norm(q, dim=-1) <= 1e-7).any()
                   for q in (obj.root_quat_w, fixture.root_quat_w))):
        return {"success": False, "reason": "invalid scene pose"}
    relative = Pose(fixture.root_pos_w, fixture.root_quat_w).inverse().multiply(
        Pose(obj.root_pos_w, obj.root_quat_w))
    axis = relative.position.new_tensor(goal["bore_axis_local"])
    axis = axis / torch.linalg.vector_norm(axis).clamp_min(1.0e-8)
    error = relative.position[0] - relative.position.new_tensor(goal["goal_offset_in_fixture_m"])
    axial = torch.dot(error, axis)
    radial_error = error - axial * axis
    radial = torch.linalg.vector_norm(radial_error).item()
    axial_offset = axial.item()
    expected_quaternion = relative.quaternion.new_tensor(
        goal["expected_object_local_quat_wxyz"]).expand_as(relative.quaternion)
    expected_axis = _rotated_axis(expected_quaternion)
    actual_axis = _rotated_axis(relative.quaternion)
    alignment = torch.sum(expected_axis * actual_axis, dim=-1).min().item()
    radial_tolerance = goal["success_radial_tolerance_m"]
    if "max_outward_offset_m" in goal:
        axial_ok = goal["min_outward_offset_m"] <= axial_offset <= goal["max_outward_offset_m"]
    elif "min_insertion_depth_m" in goal:
        axial_ok = True  # The tip-to-rim and penetration measurements determine seating.
    else:
        low, high = goal["success_axial_range_m"]
        axial_ok = low <= axial_offset <= high
    angle_limit = goal["success_axis_alignment"]
    orientation_error = None
    orientation_ok = True
    if goal["require_full_orientation"]:
        # Keyed connectors must match the whole authored pose, including twist.
        orientation_error = Pose(quaternion=relative.quaternion).angular_distance(
            Pose(quaternion=expected_quaternion)).max().item()
        orientation_ok = math.cos(orientation_error) >= angle_limit
    thread_ok = (not goal["require_thread_rotation"]
                 or thread_turn_reached(thread_yaw_rad, goal["min_thread_yaw_rad"]))
    result = {
        "success": (radial <= radial_tolerance and axial_ok and alignment >= angle_limit
                    and orientation_ok and thread_ok),
        "radial_error_m": radial,
        "radial_error_local_m": tuple(float(value) for value in radial_error.tolist()),
        "axial_error_m": axial_offset,
        "axis_alignment": alignment,
        **({"orientation_error_rad": orientation_error} if orientation_error is not None else {}),
    }
    if result["success"] and "min_insertion_depth_m" in goal:
        from benchmark.tasks.dynamic.scene import _verify_target_insertion
        try:
            result["target_insertion"] = _verify_target_insertion(env, "fixture", goal)
        except GoalNotReached as error:
            result.update(success=False, reason=str(error))
    return result


class PoseStabilityWindow:
    """Observe the collector's pose drift window without advancing simulation."""

    def __init__(self, pose, *, step_dt: float, duration_s: float = 0.5,
                 max_position_drift: float = 0.005, max_orientation_drift: float | None = 0.10,
                 axis_only: bool = False, half_turn: bool = False):
        self.steps = max(1, math.ceil(duration_s / step_dt))
        self.max_position_drift = max_position_drift
        self.max_orientation_drift = max_orientation_drift
        self.axis_only = axis_only
        self.half_turn = half_turn
        self.reset(pose)

    def reset(self, pose):
        self.start = pose.clone()
        self.stable_steps = 0
        self.peak_position_drift = self.peak_orientation_drift = 0.0

    def observe(self, pose, *, advanced: bool = True):
        import torch

        position_drift = torch.linalg.vector_norm(
            pose.position - self.start.position, dim=-1).max().item()
        orientation_drift = _orientation_distance(
            pose, self.start, axis_only=self.axis_only, half_turn=self.half_turn).max().item()
        quaternion_valid = (torch.isfinite(pose.quaternion).all()
                            & (torch.linalg.vector_norm(pose.quaternion, dim=-1) > 1e-7).all())
        if (not math.isfinite(position_drift) or not math.isfinite(orientation_drift)
                or not quaternion_valid.item()):
            raise RuntimeError("Pose stability exceeded pose drift limits: non-finite pose or zero quaternion")
        outside = (position_drift > self.max_position_drift or
                   (self.max_orientation_drift is not None and orientation_drift > self.max_orientation_drift))
        if outside:
            self.reset(pose)
        else:
            self.stable_steps += int(advanced)
            self.peak_position_drift = max(self.peak_position_drift, position_drift)
            self.peak_orientation_drift = max(self.peak_orientation_drift, orientation_drift)
        return outside, position_drift, orientation_drift

    @property
    def ready(self) -> bool:
        return self.stable_steps >= self.steps


def _verify_held_goal(env, task, goal, contract, *, source_height, object_center_local):
    import torch

    obj = env.scene["object"].data
    if (not all(torch.isfinite(value).all() for value in (obj.root_pos_w, obj.root_quat_w))
            or (torch.linalg.vector_norm(obj.root_quat_w, dim=-1) <= 1e-7).any()):
        raise RuntimeError("Held goal received an invalid scene pose")
    relation = goal["relationship"]
    if relation == "retrieved_from":
        return _verify_retrieval(env, task, goal, obj.root_pos_w[0], contract)
    center = _world_object_center(obj, object_center_local)
    value = (center[:, 2] - source_height).item()
    low, high = goal["vertical_separation_range"]
    if not math.isfinite(value):
        raise RuntimeError("Held goal received a non-finite measurement")
    result = {"success": low <= value <= high, "lift_height_m": value}
    if not result["success"]:
        result["reason"] = f"{relation}: {value:.4f}m outside [{low}, {high}]"
        return result
    tcp = env.scene["ee_frame"].data.target_pos_w[:, 0]
    distance = torch.linalg.vector_norm(tcp - center, dim=-1).item()
    robot = env.scene["robot"]
    fingers, _ = robot.find_joints(env.cfg.actions.gripper_action.joint_names)
    opening = robot.data.joint_pos[0, fingers].sum().item()
    if not math.isfinite(distance) or not math.isfinite(opening):
        raise RuntimeError("Lifted target received an invalid TCP or finger state")
    loads = _target_contact_loads(env, task, ("contact",))
    result.update(tcp_distance_m=distance, finger_joint_sum_m=opening, target_pad_forces_n=loads.tolist())
    if (distance > contract["max_grasp_distance_m"] or opening <= contract["min_finger_joint_sum_m"]
            or not np.all(loads > 0)):
        result.update(success=False, reason="lifted target is not held by the gripper")
    return result


def check_task_success(env, task: dict, *, suite: str, contract: dict, source_height=None,
                       object_center_local=None, thread_yaw_rad=None) -> dict:
    """Read current geometry and the measured turn for threaded goals."""
    if suite == "tac_extra" and not is_tabletop_task(task):
        return TaskSuccessMonitor(env, task, suite=suite).update(advanced=False)
    try:
        if suite == "tac_dynamic":
            result = _dynamic_success(env, contract["goal"], thread_yaw_rad=thread_yaw_rad)
            if result.get("reason") == "invalid scene pose":
                raise RuntimeError("TacDynamic success check received an invalid scene pose")
            check_release = result["success"] and contract["goal"]["release_after_insert"]
        elif is_recognition_task(task):
            goal = recognition_goal(task)
            result = _verify_goal(env, task, goal, contract)
            check_release = goal.get("require_released", False)
        else:
            goal = task["goals"][0]
            if goal["relationship"] in {"retrieved_from", "lifted_from"}:
                return _verify_held_goal(env, task, goal, contract, source_height=source_height,
                                         object_center_local=object_center_local)
            result = _verify_insertion(
                env, task, goal["target"], contract=contract, thread_yaw_rad=thread_yaw_rad)
            if contract["require_two_pad_contact"] and not env.cfg.grasp_geometry(env)[1].all():
                raise GoalNotReached("Held gear lost two-sided gripper contact")
            return {"success": True, **result}
        if check_release:
            result["target_released"] = _gsmini_target_released(env, task)
            if not result["target_released"]:
                result.update(success=False, reason="target is still in gripper contact")
        return result
    except GoalNotReached as exc:
        return {"success": False, "reason": str(exc)}


class TaskSuccessMonitor:
    """Per-episode geometry and persistence shared by collection and rollout."""

    def __new__(cls, env, task: dict, *, suite: str, source_height=None, object_center_local=None):
        if suite == "tac_extra" and is_extra_scene(task):
            from benchmark.tasks.extra.scenes import ExtraSceneSuccessMonitor

            return ExtraSceneSuccessMonitor(env)
        if suite == "tac_extra" and not is_tabletop_task(task):
            from benchmark.tasks.extra.environment import ExtraSuccessMonitor

            return ExtraSuccessMonitor(env, task)
        return super().__new__(cls)

    def __init__(self, env, task: dict, *, suite: str, source_height=None, object_center_local=None):
        from benchmark.backends.gsmini.geometry import _object_center_local
        from curobo.types import Pose

        self.env, self.suite = env, suite
        self.contract = success_contract(task, suite=suite)
        self.task = task
        obj = env.scene["object"].data
        goal = self.contract.get("goal", {})
        self.thread = None
        if "thread_engage_z_m" in goal:
            self.thread = EngagedThreadRotation()
            self._observe_thread()
        self.source_height = source_height
        self.object_center_local = object_center_local
        self.lift_reference = None
        if is_tabletop_task(task) and task["goals"][0]["relationship"] == "lifted_from":
            if self.object_center_local is None:
                self.object_center_local = _object_center_local(env, task)[None]
            if source_height is None:
                if task["episode_config"]["expert_family"] == "tactile_sorting":
                    self.lift_reference = PreLiftHeightReference()
                    self._update_lift_reference(env.common_step_counter)
                else:
                    center = _world_object_center(obj, self.object_center_local)
                    self.source_height = center[:, 2].clone()
        self.window = None
        self._window_support = None
        self._stability_center_local = None
        if self.contract.get("stability_reference") == "object_center":
            offset = recognition_goal(task).get("ref_local_offset")
            self._stability_center_local = _object_center_local(env, task, offset).expand_as(obj.root_pos_w)
        if self.contract["pose_window_s"]:
            self.window = PoseStabilityWindow(
                Pose(obj.root_pos_w, obj.root_quat_w), step_dt=env.step_dt,
                duration_s=self.contract["pose_window_s"],
                max_position_drift=self.contract["max_position_drift_m"],
                max_orientation_drift=self.contract["max_orientation_drift_rad"],
                axis_only=not goal.get("require_full_orientation", True),
                half_turn=goal.get("half_turn_symmetry", False))
        self.stable_steps = 0
        self._last_control_step = env.common_step_counter

    def _update_lift_reference(self, control_step):
        obj = self.env.scene["object"].data
        center = _world_object_center(obj, self.object_center_local)
        tcp = self.env.scene["ee_frame"].data.target_pos_w[0, 0]
        forces = _target_contact_loads(self.env, self.task, ("contact",))
        height = self.lift_reference.update(center[0].detach().cpu().numpy(),
            tcp.detach().cpu().numpy(), forces, step=control_step)
        if height is not None:
            self.source_height = center.new_tensor([height])

    def _observe_thread(self):
        goal = self.contract["goal"]
        if self.suite == "tac_dynamic":
            target, alignment = "fixture", goal["success_axis_alignment"]
        else:
            target, alignment = goal["target"], goal["axis_alignment_threshold"]
        self.thread.observe(self.env.common_step_counter, self.env.scene["object"].data,
                            self.env.scene[target].data, target=target,
                            radial_limit=goal["thread_engage_xy_m"], z_range=goal["thread_engage_z_m"],
                            min_alignment=alignment)

    def geometry(self) -> dict:
        if self.thread is not None:
            self._observe_thread()
        result = check_task_success(self.env, self.task, suite=self.suite, contract=self.contract,
                                    source_height=self.source_height, object_center_local=self.object_center_local,
                                    thread_yaw_rad=self.thread.yaw if self.thread is not None else None)
        if self.thread is not None:
            result.update(thread_yaw_rad=self.thread.yaw, thread_engaged=self.thread.target is not None)
        return result

    def update(self, *, advanced: bool = True) -> dict:
        from curobo.types import Pose

        control_step = self.env.common_step_counter
        advanced = advanced and control_step != self._last_control_step
        self._last_control_step = control_step
        if self.lift_reference is not None and self.source_height is None:
            if advanced:
                self._update_lift_reference(control_step)
            if self.source_height is None:
                self.stable_steps = 0
                return {"success": False, "reason": "waiting for the grasped target to begin lifting"}
        result = self.geometry()
        support = result.get("retrieval_support")
        window = self.window
        if support == "gripper" and not self.contract.get("require_stability_while_held", True):
            window = None
        if self.lift_reference is not None:
            result["lift_source_height_m"] = self.lift_reference.height_m
        if window is not None:
            obj = self.env.scene["object"].data
            position = obj.root_pos_w
            if self._stability_center_local is not None:
                position = _world_object_center(obj, self._stability_center_local)
            pose = Pose(position, obj.root_quat_w)
            if support == "gripper":
                tcp = self.env.scene["ee_frame"].data
                hand = Pose(tcp.target_pos_w[:, 0], tcp.target_quat_w[:, 0])
                pose = hand.inverse().multiply(pose)
            # Start at the first valid goal sample. Stability before entering
            # the target, or across a goal miss, cannot complete the task.
            if not result["success"] or self.stable_steps == 0 or self._window_support != support:
                window.reset(pose)
            else:
                window.observe(pose, advanced=advanced)
        self._window_support = support
        if not result["success"]:
            self.stable_steps = 0
            return result
        if advanced or self.stable_steps == 0:
            self.stable_steps += 1
        if self.stable_steps < self.contract["stable_steps"] or (window is not None and not window.ready):
            return {**result, "success": False, "reason": "task stability window incomplete"}
        if window is not None:
            result.update(peak_position_drift_m=window.peak_position_drift,
                          peak_orientation_drift_rad=window.peak_orientation_drift,
                          stable_duration_s=window.stable_steps * self.env.step_dt)
        return result


def verify_task_success(env, app, action, task: dict, *, suite: str,
                        max_wait_seconds: float | None = None) -> dict:
    """Complete the shared goal window, including previously observed insertion steps."""
    from benchmark.backends.gsmini.execution import step_env

    monitor = env.expert_success_monitor
    native_extra = suite == "tac_extra" and not is_extra_scene(task) and not is_tabletop_task(task)
    if max_wait_seconds is not None:
        required = math.ceil(max_wait_seconds / env.step_dt)
    elif native_extra:
        required = monitor.contract["stable_steps"]
    elif monitor.window is not None:
        required = monitor.window.steps
    else:
        required = monitor.contract["stable_steps"] - 1
    result = monitor.update(advanced=False)
    for _ in range(required):
        if result["success"]:
            break
        if native_extra:
            env.step(action)
        else:
            step_env(env, app, action)
        # The tabletop recorder scores every completed step, including this one.
        result = getattr(env, "expert_step_result", None)
        if result is None:
            result = monitor.update()
    if not result["success"]:
        raise GoalNotReached(f"{suite}:{task['task_id']} success unverified: {result}")
    return result

"""Sample the authored tabletop reset layouts without loading Isaac Sim.

The uniform reset event handles independent rigid objects in a
ManagerBasedEnv. These suites additionally couple source assemblies and swap
blind candidates, so those task-specific relationships are sampled here.
"""

from __future__ import annotations

import math
import random
from copy import deepcopy


# Downward GelSight Mini arm poses. The height-specific samples correspond to
# the authored fingertip heights of the special Tac tasks.
DEFAULT_ARM_JOINTS = (-0.0198828394, -0.1873406650, 0.0076694005,
                      -2.4034025985, 0.0049646816, 2.2453365042, 0.7948478983)
ARM_JOINTS_BY_FINGERTIP_HEIGHT = {
    0.12: (-0.0374469, 0.2222200, 0.0358500, -2.4011209, -0.0159408, 2.6231487, 0.7967650),
    0.22: (-0.0240020, 0.0085920, 0.0240063, -2.3618934, -0.0002959, 2.3704853, 0.7856088),
    0.24: (-0.0240289, -0.0257472, 0.0239926, -2.3442650, 0.0008423, 2.3185250, 0.7847812),
    0.28: (-0.0240827, -0.0944256, 0.0239652, -2.3090082, 0.0031187, 2.2146044, 0.7831260),
}


def robot_reset_contract(task: dict) -> dict:
    """Select the robot reset contract for the task's current scene type."""
    if task.get("scene_layout"):
        return task["episode_config"]["in_hand_reset"]
    return task.get("reset_contract", {})


def robot_joint_defaults(task: dict) -> dict[str, float]:
    contract = robot_reset_contract(task)
    if "arm_joint_positions" in contract:
        arm = contract["arm_joint_positions"]
    else:
        height = contract.get("fingertip_height")
        arm = DEFAULT_ARM_JOINTS if height is None else ARM_JOINTS_BY_FINGERTIP_HEIGHT[float(height)]
    joints = {f"panda_joint{index}": value for index, value in enumerate(arm, 1)}
    width = float(contract.get("source_gripper_joint_pos",
                               contract.get("gripper_joint_pos", 0.04)))
    joints.update({f"panda_finger_joint{side}": width for side in (1, 2)})
    return joints


def _sample_pose(rng: random.Random, region: dict, spec: dict | None = None) -> dict:
    from scipy.spatial.transform import Rotation

    limits = region["pose_range"]
    pose = {"position": [rng.uniform(*limits[axis]) for axis in ("x", "y", "z")]}
    if spec is not None and "initial_quat" in spec:
        pose["quaternion_wxyz"] = list(spec["initial_quat"])
    else:
        angles = [rng.uniform(*limits[axis]) for axis in ("roll", "pitch", "yaw")]
        pose["quaternion_wxyz"] = Rotation.from_euler("xyz", angles).as_quat(scalar_first=True).tolist()
    return pose


def _jitter_layout_xy(poses: dict, rng: random.Random, bounds: dict) -> None:
    dx = rng.uniform(*bounds["x"])
    dy = rng.uniform(*bounds["y"])
    for pose in poses.values():
        pose["position"][0] += dx
        pose["position"][1] += dy


def _sample_base(task: dict, rng: random.Random) -> dict[str, dict]:
    poses = {name: _sample_pose(rng, task["regions"][spec["initial_region"]], spec)
             for name, spec in task["objects"].items()}
    for group in task.get("randomization_groups", {}).values():
        group_pose = _sample_pose(rng, group)
        for name, offset in group["members"].items():
            poses[name]["position"] = [group_pose["position"][i] + offset[i] for i in range(3)]
            poses[name]["quaternion_wxyz"] = group_pose["quaternion_wxyz"][:]

    for permutation in task.get("randomization_permutations", []):
        units = permutation["units"]
        slots = permutation["slot_centers"]
        for unit, slot in zip(units, rng.sample(slots, len(slots))):
            anchor = poses[unit[0]]["position"]
            half_widths = permutation["jitter"]
            delta = [slot[i] + rng.uniform(-half_widths[i], half_widths[i]) - anchor[i]
                     for i in (0, 1)]
            for name in unit:
                for axis in (0, 1):
                    poses[name]["position"][axis] += delta[axis]

    if "layout_xy_range" in task:
        _jitter_layout_xy(poses, rng, task["layout_xy_range"])
    return poses


def _sample_precision(task: dict, rng: random.Random) -> dict[str, dict]:
    """Apply the three source task layouts whose JSON regions are spawn placeholders."""
    poses = _sample_base(task, rng)
    contract = task["reset_contract"]
    mode = contract["mode"]
    if mode in {"box_bottom", "object_search"}:
        from scipy.spatial.transform import Rotation

        box = poses[contract["box"]]
        box_rotation = Rotation.from_quat(box["quaternion_wxyz"], scalar_first=True)
        if mode == "box_bottom":
            part_rotation = box_rotation * Rotation.from_euler(
                "xyz", contract["rotation_euler_xyz_rad"])
            # The peg collider spans +/-9.91 mm across its local Y axis.
            bottom = min(part_rotation.apply((0, y, z))[2]
                         for y in (-0.00991, 0.00991) for z in (0.006, 0.106))
            offset = [*contract["initial_local_xy"],
                      contract["floor_top_local_z"] + contract["floor_clearance_m"] - bottom]
            quaternion = part_rotation.as_quat(scalar_first=True).tolist()
        else:
            offset = [rng.choice((0.0, 0.05)) - contract["object_center_local_xy"][0],
                      -contract["object_center_local_xy"][1],
                      contract["height_above_box_root"]]
            quaternion = box["quaternion_wxyz"][:]
        poses[contract["object"]] = {"position": (box_rotation.apply(offset) + box["position"]).tolist(),
                                     "quaternion_wxyz": quaternion}
    elif mode == "ball_sorting":
        base = poses[contract["base"]]["position"]
        golf_y, pingpong_y = ((0.05, -0.05) if rng.randrange(2) else (-0.05, 0.05))
        # Slot centre XY, measured Y offset from the USD root to centre, and support height.
        slots = {contract["golf"]: (0.0, golf_y, 0.052, 0.0095),
                 contract["table_tennis"]: (0.0, pingpong_y, 0.0, 0.0300),
                 contract["blank"]: (rng.choice((-0.10, 0.10)), 0.0, -0.0544, 0.0100)}
        for name, (center_x, center_y, root_y, height) in slots.items():
            poses[name] = {"position": [base[0] + center_x + rng.uniform(-0.012, 0.012),
                                         base[1] + center_y - root_y + rng.uniform(-0.012, 0.012),
                                         base[2] + height],
                           "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]}
    return poses


def _sample_exchange_layout(task: dict, rng: random.Random) -> dict[str, dict]:
    contract = task["reset_contract"]
    poses = deepcopy(contract["base_poses"])
    xy_only = {frozenset(group) for group in contract.get("exchange_xy_only_groups", [])}
    offsets = contract.get("exchange_center_xy_offsets", {})
    for group in contract["exchange_groups"]:
        sources = rng.sample(group, len(group))
        if frozenset(group) not in xy_only:
            poses.update({name: poses[source] for name, source in zip(group, sources)})
            continue
        # Read every source XY before assigning any destination.
        positions = {name: poses[name]["position"][:2] for name in group}
        for name, source in zip(group, sources):
            source_offset = offsets.get(source, (0.0, 0.0))
            own_offset = offsets.get(name, (0.0, 0.0))
            poses[name]["position"][:2] = [
                positions[source][axis] + source_offset[axis] - own_offset[axis] for axis in (0, 1)
            ]
    _jitter_layout_xy(poses, rng, contract["shared_xy_range"])
    return poses


def _sample_blind_permutation(task: dict, rng: random.Random) -> dict[str, dict]:
    contract = task["reset_contract"]
    poses = _sample_base(task, rng)
    station = poses[contract["station"]]
    for axis, half_width in enumerate(contract["station_xy_jitter"]):
        station["position"][axis] += rng.uniform(-half_width, half_width)
    roles = contract["roles"].values()
    slots = rng.sample(contract["cell_centers"], len(roles))
    for role, slot in zip(roles, slots):
        jitter = contract["jitter_half_xy"]
        local = [slot[axis] + rng.uniform(-jitter[axis], jitter[axis])
                 for axis in (0, 1)]
        if "support_cradle" in contract:
            cradle = contract["support_cradle"]
            # Seat the sphere above its nearest rail after XY jitter.
            edge_distance = min(cradle["half_xy"][axis] - abs(local[axis] - slot[axis])
                                for axis in (0, 1))
            radius = role["collision_radius"]
            height = (cradle["top_z"] + math.sqrt(radius**2 - edge_distance**2)
                      + cradle["clearance_m"])
        else:
            height = role["z"]
        local.append(height)
        center_offset = role.get("geometry_center_offset", (0.0, 0.0, 0.0))
        poses[role["object"]]["position"] = [station["position"][axis]
                                             + local[axis] - center_offset[axis]
                                             for axis in range(3)]
    return poses


_TABLETOP_SAMPLERS = {
    None: _sample_base,
    "in_hand": _sample_base,
    "exchange_layout": _sample_exchange_layout,
    "blind_permutation": _sample_blind_permutation,
    "box_bottom": _sample_precision,
    "object_search": _sample_precision,
    "ball_sorting": _sample_precision,
}


def sample_reset(task: dict, seed: int) -> dict[str, dict]:
    """Sample positions and wxyz quaternions; held objects are seated before physics."""
    mode = task.get("reset_contract", {}).get("mode")
    if mode == "extra":
        from benchmark.tasks.extra.environment import sample_extra_reset
        return sample_extra_reset(task, seed)
    if "_eval_nominal_task" in task:
        from benchmark.scene.perturbations import perturb_reset_poses
        nominal = task["_eval_nominal_task"]
        poses = sample_reset(nominal, seed)
        return perturb_reset_poses(nominal, poses, task["_eval_object_scale"])
    return _TABLETOP_SAMPLERS[mode](task, random.Random(seed))


def reset_event(env, env_ids, task: dict, *, seed: int) -> None:
    """Write robot joints and sampled objects from the selected task configuration."""
    import torch

    ids = torch.as_tensor(env_ids, dtype=torch.long)
    plans = [sample_reset(task, seed + env_id) for env_id in ids.tolist()]
    ids = ids.to(env.device)
    robot = env.scene["robot"]
    joint_values = robot_joint_defaults(task)
    joint_pos = robot.data.default_joint_pos[ids]
    joint_indices = [robot.joint_names.index(name) for name in joint_values]
    joint_pos[:, joint_indices] = joint_pos.new_tensor(list(joint_values.values()))
    names = task["objects"]
    assets = [env.scene["object" if name == task["obj_of_interest"][0] else name] for name in names]
    # Object-major layout keeps each simulator write contiguous across environments.
    root_poses = torch.tensor([
        [(*plan[name]["position"], *plan[name]["quaternion_wxyz"]) for plan in plans]
        for name in names
    ], device=env.device, dtype=torch.get_default_dtype()).reshape(len(names), len(plans), 7)
    root_poses[..., :3] += env.scene.env_origins[ids]
    robot.write_joint_state_to_sim(joint_pos, torch.zeros_like(joint_pos), env_ids=ids)
    robot.set_joint_position_target(joint_pos, env_ids=ids)
    root_velocity = torch.zeros((len(ids), 6), device=env.device)
    for asset, root_pose in zip(assets, root_poses):
        asset.write_root_pose_to_sim(root_pose, env_ids=ids)
        asset.write_root_velocity_to_sim(root_velocity, env_ids=ids)

"""Physical TacDynamic episode preparation shared by collection and evaluation."""

from collections import deque
from contextlib import contextmanager
import math


class DynamicRuntimeMixin:
    """Track fixture motion identically while preparing and running an episode."""

    def __init__(self, *args, dynamic_task, **kwargs):
        self.track_fixture_motion = bool(dynamic_task["episode_config"]["in_hand_reset"])
        self.reset_fixture_motion()
        super().__init__(*args, **kwargs)

    def reset_fixture_motion(self):
        self.fixture_pose_history = None
        self.fixture_velocity_y = None

    def step(self, action):
        result = super().step(action)
        if self.track_fixture_motion:
            if self.fixture_pose_history is None:
                self.fixture_pose_history = deque(maxlen=math.ceil(0.5 / self.step_dt) + 1)
            self.fixture_pose_history.append((
                self.common_step_counter,
                self.scene["fixture"].data.root_pos_w[:, 1].clone(),
            ))
            if len(self.fixture_pose_history) > 1:
                first_step, first_position = self.fixture_pose_history[0]
                last_step, last_position = self.fixture_pose_history[-1]
                self.fixture_velocity_y = (last_position - first_position) / (
                    (last_step - first_step) * self.step_dt)
        return result


def make_dynamic_environment_config(app, task, reset, seed, *, recorded_contract=None):
    """Load the authored moving scene and configure its conveyor and environment."""
    from benchmark.tasks.dynamic import scene

    stage = scene._load_dynamic_stage(app, task)
    paths = scene._prepare_dynamic_scene(
        stage, task, reset, include_held_payload=True,
        drop_clearance_m=float(task["episode_config"]["platform_drop_clearance_m"]))
    scene.configure_conveyor_motor(stage, reset["belt_speed_mps"])
    cfg = scene._make_env_cfg(seed, task, stage, paths, recorded_contract=recorded_contract)
    return stage, paths, cfg


def _dynamic_planner_robot(env):
    from benchmark.backends.gsmini.sensors import planner_robot
    from benchmark.catalog import ASSETS, ROBOT_ASSET

    # Dynamic scenes reference an authored robot and have no robot spawner.
    return planner_robot(env, robot_usd_path=ASSETS / ROBOT_ASSET)


def dynamic_planner_options(task_id):
    """Use the collector's IK and trajectory configuration for the same moving target."""
    return dict(velocity_scale=0.5 if task_id == 0 else 1.0 if task_id in (1, 6) else 2 ** -0.5,
                trajectory_knots=None if task_id in (0, 1) else 6 if task_id in (5, 10) else 8)


def read_dynamic_world(env, names, *, obstacles):
    from benchmark.backends.gsmini.workspace import read_collision_world

    return read_collision_world(env, obstacle_paths=tuple(obstacles[name] for name in names),
                                robot_link_path="/World/FrankaArm/panda_link0")


@contextmanager
def dynamic_motion_planner(env, seed, obstacles, *, session=None, **options):
    """Prepare the same robot and collision worlds for collection and reset-time IK."""
    from benchmark.backends.gsmini.motion import collection_motion_planner

    initial_names = (name for name in obstacles if name not in ("object", "fixture"))
    world = read_dynamic_world(env, initial_names, obstacles=obstacles)
    full_world = read_dynamic_world(env, obstacles, obstacles=obstacles)
    options["robot_config"] = _dynamic_planner_robot
    with collection_motion_planner(env, seed, world, full_world, session=session, **options) as planner:
        yield planner


def _stage_pregrasp(env, action, config):
    """Raise the empty hand before placing the payload clear of the moving belt."""
    import torch
    from benchmark.backends.gsmini.environment import _hold_current_arm_action
    from benchmark.scene.reset import robot_joint_defaults

    nominal = action[:, :-1].clone()
    arm = env.action_manager.get_term("arm_action")
    robot = env.scene["robot"]
    ids, names = robot.find_joints(arm.cfg.joint_names, preserve_order=arm.cfg.preserve_order)
    staging = dict(config, fingertip_height=config["pregrasp_fingertip_height"])
    joints = robot_joint_defaults({"reset_contract": staging})
    raised = action.new_tensor([joints[name] for name in names]).expand(env.num_envs, -1)
    robot.write_joint_state_to_sim(raised, torch.zeros_like(raised), joint_ids=ids)
    robot.set_joint_position_target(raised, joint_ids=ids)
    _hold_current_arm_action(env, action)
    env.sim.forward()
    frame = env.scene["ee_frame"]
    frame.reset()
    frame.update(0.0, force_recompute=True)
    return nominal


def _preclose_gripper(env, app, action, config):
    from benchmark.backends.gsmini.execution import hold, step_env
    from benchmark.contracts import gripper_action_metadata

    target = float(config["preclose_command"])
    ramp_s = config.get("preclose_ramp_s", 0.0)
    if ramp_s <= 0:
        action[:, -1] = target
        hold(env, app, action, 0.5)
        return

    robot = env.scene["robot"]
    fingers, _ = robot.find_joints(env.cfg.actions.gripper_action.joint_names)
    limits = gripper_action_metadata(env)
    opened, closed = (action.new_tensor(limits[key]).mean() for key in ("open", "closed"))
    width = robot.data.joint_pos[:, fingers].mean(dim=-1)
    initial = (2 * (width - closed) / (opened - closed) - 1).clamp(-1, 1)
    ramp_steps = max(1, round(ramp_s / env.step_dt))
    for step in range(1, round(0.5 / env.step_dt) + 1):
        action[:, -1] = initial + min(step / ramp_steps, 1.0) * (target - initial)
        step_env(env, app, action)


def _settle_at_rollout_pose(env, app, action, nominal):
    """Lower the held payload within the recorded 1.8 s conveyor settling interval."""
    from benchmark.backends.gsmini.execution import step_env

    raised = action[:, :-1].clone()
    start = round(0.65 / env.step_dt)
    duration = max(1, round(0.85 / env.step_dt))
    for step in range(1, round(1.8 / env.step_dt) + 1):
        phase = min(1.0, max(0.0, (step - start) / duration))
        fraction = phase * phase * (3.0 - 2.0 * phase)
        action[:, :-1] = raised + fraction * (nominal - raised)
        step_env(env, app, action)


def prepare_dynamic_episode(env, app, task, payload_task, reset, paths, *, after_grasp=None):
    """Prepare the payload and settle the conveyor before planning or recording."""
    import torch
    from benchmark.backends.gsmini.environment import _hold_current_arm_action
    from benchmark.backends.gsmini.execution import hold
    from benchmark.expert.tabletop import _initialize_in_hand
    from benchmark.tasks.dynamic.scene import (
        _belt_range, _verify_source_seating, moving_asset_role, settled_platform_mount, settling_physics,
    )

    episode = task["episode_config"]
    moving_role = moving_asset_role(task)
    in_hand = episode["in_hand_reset"]
    action = torch.zeros_like(env.action_manager.action)
    _hold_current_arm_action(env, action)
    print(f"[RESET] TacDynamic {task['task_id']}", flush=True)
    nominal = None
    if in_hand:
        env.task = payload_task
        if "pregrasp_fingertip_height" in in_hand:
            nominal = _stage_pregrasp(env, action, in_hand)
        env.sim.forward()
        env.scene.update(0.0)
        _initialize_in_hand(env, payload_task)
        _preclose_gripper(env, app, action, in_hand)
        if after_grasp is not None:
            after_grasp()

    action[:, -1] = float(in_hand["transport_command"]) if in_hand else 1.0
    with settling_physics(env):
        if nominal is None:
            hold(env, app, action, 1.8)
        else:
            _settle_at_rollout_pose(env, app, action, nominal)

    env.settled_platform_mount = settled_platform_mount(env, episode)
    if paths["source_holder"]:
        _verify_source_seating(env.sim.stage, paths, env.scene)

    moving_asset = env.scene[moving_role]
    platform = env.scene["platform"].data
    carried_speed = abs(moving_asset.data.root_vel_w[0, 1].item())
    expected_speed = reset["belt_speed_mps"]
    belt_top_z = float(_belt_range(env.sim.stage)[1][2])
    platform_bottom_z = platform.root_pos_w[0, 2].item() - float(episode["platform_size_m"][2]) / 2
    platform_clearance = platform_bottom_z - belt_top_z
    if abs(platform_clearance) > 0.005:
        raise RuntimeError(
            f"The platform did not settle on the physical conveyor: "
            f"bottom={platform_bottom_z:.5f}m, belt={belt_top_z:.5f}m, "
            f"clearance={platform_clearance:.5f}m, "
            f"velocity={platform.root_vel_w[0].tolist()}"
        )
    if abs(platform.root_vel_w[0, 1].item()) < expected_speed * 0.35:
        raise RuntimeError(
            f"PhysX did not carry the platform at the configured belt speed: "
            f"platform={platform.root_vel_w[0, 1].item():.5f}m/s, "
            f"asset={moving_asset.data.root_vel_w[0, 1].item():.5f}m/s, "
            f"expected={expected_speed:.5f}m/s"
        )
    if carried_speed < expected_speed * 0.25:
        holder_state = None
        if paths["source_holder"]:
            holder = env.scene["source_holder"].data
            holder_state = {"position": holder.root_pos_w[0].tolist(),
                            "velocity": holder.root_vel_w[0].tolist()}
        raise RuntimeError(
            "The dynamic task asset is not moving with its platform: "
            f"path={paths[moving_role]}, "
            f"asset_position={moving_asset.data.root_pos_w[0].tolist()}, "
            f"asset_velocity={moving_asset.data.root_vel_w[0].tolist()}, "
            f"platform_position={platform.root_pos_w[0].tolist()}, "
            f"platform_velocity={platform.root_vel_w[0].tolist()}, "
            f"source_holder={holder_state}, expected_speed={expected_speed:.5f}m/s"
        )
    return action

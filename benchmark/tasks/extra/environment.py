"""Extra suite layouts, passive mechanisms and GSmini reset/step environment.

Catalog, reset sampling and progress checks import without Isaac. Construct
ExtraEnvironment only after AppLauncher(enable_cameras=True).
"""

from __future__ import annotations

from copy import deepcopy
import math
import random

from benchmark.catalog import is_extra_scene
from benchmark.tasks.extra.contact import CONTACT_KINDS
from benchmark.tasks.extra.cutting import CuttingRuntime, cutting_goal
from benchmark.tasks.extra.progress import advance_sample
from benchmark.tasks.extra.registry import IMPLEMENTATIONS


def sample_extra_reset(task, seed, *, reachable=None):
    """Sample one common SE(2) transform, preserving every assembly offset."""
    from scipy.spatial.transform import Rotation
    from benchmark.tasks.extra.visuals import layout_frame_report, required_reset_range_report

    full_range = required_reset_range_report(task)
    if full_range is not None and not full_range["passed"]:
        raise ValueError(f"Extra task {task['task_id']} reset range fails AgentView framing: {full_range}")
    rng = random.Random(seed)
    contract = task["reset_contract"]
    max_attempts = contract["max_attempts"]
    widths = contract["xy_jitter_m"]
    yaw_width = contract["yaw_jitter_rad"]
    anchor = contract["anchor_m"]
    for _ in range(max_attempts):
        dx, dy = (rng.uniform(-x, x) for x in widths)
        yaw = rng.uniform(-yaw_width, yaw_width)
        layout = Rotation.from_euler("z", yaw)
        poses = {}
        for name, spec in task["objects"].items():
            joints = dict(spec["joint_defaults"])
            for joint, bounds in spec["joint_position_ranges"].items():
                joints[joint] = rng.uniform(*bounds)
            if spec["reset_frame"] == "robot_hand":
                position = list(spec["initial_position"])
                quaternion = list(spec["initial_quat"])
            else:
                x, y, z = spec["initial_position"]
                offset = layout.apply([x-anchor[0], y-anchor[1], 0.]).tolist()
                orientation = layout * Rotation.from_quat(spec["initial_quat"], scalar_first=True)
                position = [anchor[0]+dx+offset[0], anchor[1]+dy+offset[1], z]
                quaternion = orientation.as_quat(scalar_first=True).tolist()
            poses[name] = {"position": position, "quaternion_wxyz": quaternion,
                           "joint_positions": joints}
        if task["episode_config"]["task_type"] == "surface_inspection":
            from benchmark.tasks.extra.inspection import sample_slots
            sample_slots(poses, rng)
        if not layout_frame_report(task, poses, full_range=full_range)["passed"]:
            continue
        if reachable is None or reachable(poses):
            return poses
    raise RuntimeError(f"No reachable Extra layout inside AgentView after {max_attempts} attempts")


def extra_success_contract(task):
    if is_extra_scene(task):
        from benchmark.tasks.extra.scenes import extra_scene_success_contract
        return extra_scene_success_contract(task)
    episode = task["episode_config"]
    kind = episode["task_type"]
    goal = cutting_goal(task) if kind == "slice" else deepcopy(task["goals"][0])
    contract = {"format": "tacmind.extra.mechanism-goals", "suite": "tac_extra", "backend": "gsmini",
                "task_id": task["task_id"], "frame": "reset_mechanism", "pose_window_s": 0.0,
                "stable_steps": math.ceil(task["success_config"]["stable_duration_s"] / 0.05),
                "goal": goal, **deepcopy(task["success_config"])}
    native_format = None
    if kind in CONTACT_KINDS:
        native_format = "contact"
        if kind == "roll":
            goal["roll_direction"] = "either"
    elif kind == "stand":
        from benchmark.tasks.extra.placement import max_cradle_distance
        native_format = "standing"
        goal.update(max_cradle_distance_xy_m=max_cradle_distance(goal), outside_cradle_footprint=True)
        del goal["placement_offset_local_m"], goal["placement_tolerance_m"]
    elif kind == "slice":
        contract.update(format="tacmind.extra.cutting-goals", frame="live_food_and_board",
                        cutting_model=episode["cutting_model"])
    elif kind in {"drawer", "door"}:
        contract["format"] = "tacmind.extra.cabinet-goals"
    elif kind in {"press_slide", "surface_inspection"}:
        native_format = kind.replace("_", "-")
    elif kind in {"wipe_bottle", "wipe_whiteboard"}:
        native_format = "wiping"
        contract["frame"] = "live_surface"
    elif kind == "ram":
        native_format = "ram-indentation-limited"
        contract["frame"] = "live_socket"
        goal.pop("rotation_tolerance_rad", None)
        goal["orientation_check"] = "PCB edge fits the live socket channel and the key fits its notch"
    if native_format:
        contract.update(format=f"tacmind.extra.{native_format}-goals", sampling="native physics steps",
                        physics_dt=episode["physics_dt"])
    return contract


def switch_effort(position, velocity, *, well_rad, potential_coefficient, damping_nm_s):
    """-dU/dq - c*qdot, U=k/4*(q²-a²)². No goal-conditioned actuation."""
    return -potential_coefficient * position * (position**2-well_rad**2) - damping_nm_s * velocity


class ExtraProgress:
    """Pure, per-episode history; simulator truth is diagnostic input, never an action."""

    def __new__(cls, task):
        progress = IMPLEMENTATIONS[task["episode_config"]["task_type"]].load("progress")
        if progress is not cls:
            return progress(task)
        return super().__new__(cls)

    def __init__(self, task):
        self.kind = task["episode_config"]["task_type"]
        self.goal = cutting_goal(task) if self.kind == "slice" else task["goals"][0]
        self.config = task["success_config"]
        self.last_sample = None
        self.samples = 0
        self.contact_seen = False
        self.pressed = False
        self.press_time = self.stable_time = 0.0
        self.trace_frames = self.contact_frames = self.support_frames = 0
        self.next_bin = 0
        self.trace_time = self.contact_gap = 0.0
        self.crossed = False
        self.support_gap_s = 0.0
        self.lost_support = False
        self.grip_reference_xyzw = None
        self.cabinet_attachment_lost = False
        self.tool_grasp_lost = False
        self.result = {"success": False, "reason": "no physical interaction observed"}

    def update(self, sample, dt, *, sample_id, advanced=True):
        if not advance_sample(self, sample_id, advanced):
            return dict(self.result)
        contact = sample["gel_force_n"] >= self.config["contact_threshold_n"]
        self.contact_seen |= contact
        if (self.kind == "pivot" and self.grip_reference_xyzw is None
                and all(sample[f"{side}_gel_force_n"] >= self.config["contact_threshold_n"]
                        for side in ("left", "right"))):
            self.grip_reference_xyzw = sample["grip_rotation_xyzw"]
        if self.kind in {"drawer", "door", "valve", "button", "switch"}:
            quiet = abs(sample["joint_speed"]) <= self.config["max_joint_speed"]
        if self.kind in {"drawer", "door"}:
            self.cabinet_attachment_lost |= not bool(sample["cabinet_intact"])
        ready = False
        goal = self.goal
        if self.kind == "drawer":
            ready = sample["joint_position"] >= goal["minimum_m"] and quiet
        elif self.kind == "door":
            ready = sample["joint_displacement"] >= goal["minimum_rad"] and quiet
        elif self.kind == "valve":
            ready = abs(sample["joint_displacement"]-goal["target_rad"]) <= goal["tolerance_rad"] and quiet
        elif self.kind == "button":
            self.press_time = self.press_time+dt if contact and sample["depth_m"] >= goal["press_depth_m"] else 0.0
            self.pressed |= self.press_time + 1e-9 >= goal["press_duration_s"]
            ready = self.pressed and sample["depth_m"] <= goal["release_depth_m"] and sample["robot_force_n"] < 0.05 and quiet
        elif self.kind == "switch":
            self.crossed |= self.contact_seen and sample["joint_position"] > 0.0
            ready = self.crossed and abs(sample["joint_position"]-goal["target_rad"]) <= goal["tolerance_rad"] and sample["robot_force_n"] < 0.05 and quiet
        elif self.kind == "cap":
            ready = (sample["withdrawal_m"] >= goal["minimum_m"] and sample["clearance_m"] >= goal["clearance_m"]
                     and sample["object_speed_m_s"] < 0.01 and sample["holder_force_n"] < 0.05)
        elif self.kind == "contour":
            index = int(sample["path_bin"])
            on_path = contact and sample["cross_track_m"] <= goal["cross_track_m"]
            if self.next_bin or (on_path and index == 0):
                self.contact_gap = 0.0 if on_path else self.contact_gap+dt
                # At 20 Hz a continuous contact patch can move across two
                # adjacent 4 mm bins between observations; large jumps do not
                # count as traversal. Preparation at the start is not tracing.
                if on_path and self.next_bin <= index <= self.next_bin+1:
                    self.next_bin = index+1
                if self.next_bin >= 2:
                    self.trace_frames += 1
                    self.trace_time += dt
                    self.contact_frames += int(on_path)
                if self.contact_gap > goal["max_contact_gap_s"]:
                    self.next_bin = self.trace_frames = self.contact_frames = 0
                    self.trace_time = self.contact_gap = 0.0
            ready = (self.next_bin/goal["bins"] >= goal["coverage"]
                     and self.contact_frames/max(1, self.trace_frames) >= goal["contact_fraction"]
                     and self.trace_time >= goal["minimum_duration_s"] and on_path)
        elif self.kind == "pivot":
            if self.contact_seen:
                self.trace_frames += 1
                supported = sample["table_force_n"] >= 0.05
                self.support_frames += int(supported)
                self.support_gap_s = 0.0 if supported else self.support_gap_s+dt
                self.lost_support |= self.support_gap_s > 0.15+1e-9
            ready = (abs(sample["pivot_rad"]-goal["target_rad"]) <= goal["tolerance_rad"]
                     and sample["relative_rotation_rad"] >= goal["relative_rotation_min_rad"]
                     and not self.lost_support
                     and sample["off_axis_rad"] <= goal["tolerance_rad"]
                     and sample["table_force_n"] >= 0.05
                     and self.support_frames/max(1, self.trace_frames) >= goal["support_fraction"]
                     and sample["object_speed_m_s"] < 0.01)
        elif self.kind == "slice":
            self.tool_grasp_lost |= not bool(sample["tool_grasped"])
            if "target_pieces" in goal:
                separated = sample["pieces_count"] == goal["target_pieces"]
                clear = sample["knife_food_contact_force_n"] < goal["knife_food_contact_threshold_n"]
            else:
                separated = sample["separation_m"] >= goal["minimum_separation_m"]
                clear = sample["knife_clearance_m"] >= goal["knife_clearance_m"]
            ready = (sample["target_plane_released"] and sample["cut_count"] == goal["required_cuts"]
                     and separated
                     and sample["all_pieces_on_board"] and sample["tool_lifted"] and sample["tool_grasped"]
                     and clear
                     and sample["max_piece_speed_m_s"] <= goal["max_piece_speed_m_s"]
                     and not self.tool_grasp_lost)
        ready = ready and self.contact_seen
        if self.kind in {"drawer", "door"}:
            ready = ready and not self.cabinet_attachment_lost
        self.stable_time = self.stable_time+dt if ready else 0.0
        duration = goal["release_duration_s"] if self.kind == "button" else self.config["stable_duration_s"]
        success = ready and (self.kind == "contour" or self.stable_time+1e-9 >= duration)
        self.result = {"success": success, "contact_seen": self.contact_seen,
                       "stable_duration_s": self.stable_time, "metrics": dict(sample)}
        if self.kind in {"drawer", "door"}:
            self.result["history"] = {"cabinet_attachment_lost": self.cabinet_attachment_lost}
        if self.kind == "slice":
            self.result["history"] = {"tool_grasp_lost": self.tool_grasp_lost}
        if self.kind == "contour":
            self.result["history"] = {"covered_bins": self.next_bin, "total_bins": goal["bins"],
                                      "contact_fraction": self.contact_frames/max(1,self.trace_frames)}
        elif self.kind == "pivot":
            self.result["history"] = {"support_fraction": self.support_frames/max(1,self.trace_frames),
                                      "lost_support": self.lost_support}
        if not success:
            self.result["reason"] = "task history or stability window incomplete"
        return dict(self.result)


class ExtraSuccessMonitor:
    """Adapter for the shared TaskSuccessMonitor interface."""

    def __init__(self, env, task):
        self.env, self.task = env, task
        self.contract = extra_success_contract(task)
        self.window = None

    def update(self, *, advanced=True):
        if IMPLEMENTATIONS[self.task["episode_config"]["task_type"]].runtime is not None:
            return deepcopy(self.env.progress.result)
        # step() already sampled this control step. Match ExtraProgress's
        # no-advance rule before copying physical tensors back to the CPU.
        if not advanced or self.env.progress.last_sample == self.env.extra_step_counter:
            return dict(self.env.progress.result)
        return self.env.progress.update(self.env.read_task_state(), self.env.step_dt,
                                        sample_id=self.env.extra_step_counter, advanced=advanced)


def gel_surface_data(env, side):
    """Current surface/shear sample, independent of the native normal-force history."""
    return env.scene[f"gsmini_{side}_surface_contact"].data


def make_extra_env_cfg(task, seed=0, *, device="cuda:0", cameras=True, recorded_contract=None):
    """Reuse GSmini's robot/control/sensors; add rigid objects or articulations."""
    dt = task["episode_config"]["physics_dt"]
    import isaaclab.envs  # noqa: F401 -- initialize envs before importing manager classes.
    import isaaclab.sim as sim_utils
    from isaaclab.assets import AssetBaseCfg, ArticulationCfg, RigidObjectCfg
    from isaaclab.actuators import IdealPDActuator, IdealPDActuatorCfg, ImplicitActuatorCfg
    from isaaclab.managers import ObservationGroupCfg, ObservationTermCfg
    from isaaclab.utils import configclass
    from isaaclab.envs import mdp
    from benchmark.backends.gsmini.sensors import FrankaGsminiLiftEnvCfg, configure_contact_sensors
    from benchmark.catalog import object_asset
    from benchmark.backends.gsmini.environment import _configure_expert_env_cfg
    from benchmark.scene.cameras import configure_rgb_cameras
    from benchmark.scene.reset import robot_joint_defaults
    from benchmark.scene.visuals import configure_task_lighting

    cfg = FrankaGsminiLiftEnvCfg()
    _configure_expert_env_cfg(cfg, seed, task)
    cfg.sim.device = device
    cfg.sim.dt = dt
    cfg.decimation = round(task["episode_config"]["control_dt"] / cfg.sim.dt)
    cfg.sim.render_interval = cfg.decimation
    cfg.sim.enable_scene_query_support = True
    cfg.sim.physx.min_position_iteration_count = 16
    cfg.sim.physx.min_velocity_iteration_count = 16 if task["episode_config"]["task_type"] == "roll" else 4
    cfg.sim.physx.enable_external_forces_every_iteration = True
    if task["episode_config"]["task_type"] in {"roll", "gears", "hang", "slip", "stand", "press_slide"}:
        # Share the contact expert's PGS profile with collection and evaluation.
        cfg.sim.physx.solver_type = 0
    @configclass
    class RobotObservationsCfg(ObservationGroupCfg):
        joint_positions = ObservationTermCfg(func=mdp.joint_pos)
        joint_velocities = ObservationTermCfg(func=mdp.joint_vel)
        last_action = ObservationTermCfg(func=mdp.last_action)
        enable_corruption = False
        concatenate_terms = True

    cfg.observations.policy = RobotObservationsCfg()
    cfg.terminations.object_dropping = None
    cfg.terminations.success = None
    cfg.events.reset_robot_joints = None
    cfg.scene.robot.init_state.pos = tuple(task["robot_base_pos"])
    cfg.scene.robot.init_state.rot = tuple(task["robot_base_ori"])
    cfg.scene.robot.init_state.joint_pos = robot_joint_defaults(task)
    if task["episode_config"]["task_type"] == "slice":
        from benchmark.catalog import ASSETS
        cfg.scene.robot.spawn.usd_path = str(ASSETS / task["episode_config"]["robot_asset"])
    fixture = task["fixtures"]["living_room_table"]
    cfg.scene.table = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/Table",
        init_state=AssetBaseCfg.InitialStateCfg(pos=fixture["initial_pose"], rot=fixture["initial_quat"]),
        spawn=sim_utils.UsdFileCfg(usd_path=str(object_asset(fixture["type"])), scale=tuple(fixture["scale"])))
    cfg.scene.object = None
    poses = sample_extra_reset(task, seed)

    class BistableActuator(IdealPDActuator):
        def compute(self, control_action, joint_pos, joint_vel):
            goal = task["goals"][0]
            self.computed_effort = switch_effort(joint_pos, joint_vel,
                **{k: goal[k] for k in ("well_rad", "potential_coefficient", "damping_nm_s")})
            self.applied_effort = self._clip_effort(self.computed_effort)
            control_action.joint_efforts = self.applied_effort
            control_action.joint_positions = control_action.joint_velocities = None
            return control_action

    for name, spec in task["objects"].items():
        pose = poses[name]
        spawn = sim_utils.UsdFileCfg(usd_path=str(object_asset(spec["type"])), scale=tuple(spec["scale"]),
                                     activate_contact_sensors=True)
        if task["episode_config"]["task_type"] == "ram" and name == "socket":
            from benchmark.tasks.extra.assembly import spawn_socket
            spawn.func = spawn_socket
        if task["episode_config"]["task_type"] in {"wipe_bottle", "wipe_whiteboard"} and name == "surface":
            from benchmark.tasks.extra.wiping import spawn_surface
            spawn.func = spawn_surface
        if task["episode_config"]["task_type"] == "slice":
            spawn.rigid_props = sim_utils.RigidBodyPropertiesCfg(
                solver_position_iteration_count=64, solver_velocity_iteration_count=4,
                max_depenetration_velocity=0.3, linear_damping=0.1, angular_damping=0.1)
            if task["episode_config"]["shared_scene"] and name in task["episode_config"]["food_names"]:
                spawn.rigid_props.solver_velocity_iteration_count = 1
                if task["episode_config"]["original_task_type"] == "dice":
                    spawn.rigid_props.linear_damping = .3
                    spawn.rigid_props.angular_damping = 1.
        if spec["asset_kind"] == "articulation":
            actuators = {}
            if task["episode_config"]["task_type"] == "switch":
                actuators["bistable"] = IdealPDActuatorCfg(class_type=BistableActuator,
                    joint_names_expr=["toggle"], stiffness=0.0, damping=0.0,
                    effort_limit=1.0, effort_limit_sim=1.0)
            else:
                for joint, passive in spec["passive_actuators"].items():
                    actuators[joint] = ImplicitActuatorCfg(joint_names_expr=[joint],
                        stiffness=passive["stiffness"], damping=passive["damping"], effort_limit_sim=100.0)
            asset_cfg = ArticulationCfg(prim_path=f"{{ENV_REGEX_NS}}/{name}", spawn=spawn,
                init_state=ArticulationCfg.InitialStateCfg(pos=pose["position"], rot=pose["quaternion_wxyz"],
                                                          joint_pos=pose["joint_positions"]), actuators=actuators)
        else:
            asset_cfg = RigidObjectCfg(prim_path=f"{{ENV_REGEX_NS}}/{name}", spawn=spawn,
                init_state=RigidObjectCfg.InitialStateCfg(pos=pose["position"], rot=pose["quaternion_wxyz"]))
        setattr(cfg.scene, name, asset_cfg)
    implementation = IMPLEMENTATIONS[task["episode_config"]["task_type"]]
    configure_rgb_cameras(cfg.scene, suite="tac_extra")
    if implementation.runtime is not None:
        cfg.scene.wristview.width = cfg.scene.agentview.width
        cfg.scene.wristview.height = cfg.scene.agentview.height
    if recorded_contract is not None:
        from benchmark.contracts import configure_recorded_environment
        configure_recorded_environment(cfg, recorded_contract)
    filters = [f"{{ENV_REGEX_NS}}/{name}/{body}"
               for name, spec in task["objects"].items() for body in spec["contact_bodies"]]
    configure_contact_sensors(cfg, filters)
    if task["episode_config"]["task_type"] == "slice":
        from isaaclab.sensors import ContactSensorCfg
        from benchmark.backends.gsmini.sensors import PhysicsStepContactSensor
        i = task["episode_config"]["cut_plane_index"]
        names = (task["episode_config"]["food_names"] if task["episode_config"].get("shared_scene") else
                 ["mechanism" if j == 4 else f"piece_{j}" for j in (i, i+1)])
        cfg.scene.knife_food_contact = ContactSensorCfg(
            class_type=PhysicsStepContactSensor,
            prim_path="{ENV_REGEX_NS}/knife/Piece", update_period=0.0,
            history_length=cfg.decimation,
            filter_prim_paths_expr=[f"{{ENV_REGEX_NS}}/{name}/Piece" for name in names])
    for side in ("left", "right"):
        contact = getattr(cfg.scene, f"gsmini_{side}_contact")
        if task["episode_config"]["task_type"] == "slice":
            # Normal histories remain at physics rate. Raw contact-buffer
            # aggregation synchronizes CUDA; surface/shear is consumed at 20 Hz.
            setattr(cfg.scene, f"gsmini_{side}_surface_contact", ContactSensorCfg(
                prim_path=contact.prim_path, update_period=task["episode_config"]["control_dt"],
                history_length=0, filter_prim_paths_expr=list(contact.filter_prim_paths_expr),
                track_contact_points=True, track_friction_forces=True,
                max_contact_data_count_per_prim=64))
            if task["episode_config"].get("shared_scene"):
                # Reuse GSmini's existing float64 periodic clock for long
                # all-seam episodes; keep Extra8/9's accepted path unchanged.
                getattr(cfg.scene, f"gsmini_{side}_surface_contact").class_type = PhysicsStepContactSensor
        else:
            contact.track_contact_points = True
            contact.track_friction_forces = True
            contact.max_contact_data_count_per_prim = 64
    from benchmark.tasks.extra.contact_runtime import configure_contact_sensors as configure_task_contacts
    if implementation.runtime is not None:
        # Temporal DLAA retains the previous seeded pose across GPU resets.
        # FXAA refreshes the four camera streams without stepping physics.
        cfg.sim.render.antialiasing_mode = "FXAA"
        configure_task_contacts(cfg, task)
        if implementation.contacts is not None:
            implementation.load("contacts")(cfg)
        if task["episode_config"]["task_type"] == "stand":
            cfg.scene.support_contact.filter_prim_paths_expr.append("{ENV_REGEX_NS}/cradle/Fixture")
    if task["episode_config"]["task_type"] in {"pivot", "cap"}:
        from isaaclab.sensors import ContactSensorCfg
        body = task["objects"]["mechanism"]["contact_bodies"][0]
        targets = (["support/Support"]
                   if task["episode_config"]["task_type"] == "pivot" else ["holder/Left", "holder/Right"])
        cfg.scene.support_contact = ContactSensorCfg(prim_path=f"{{ENV_REGEX_NS}}/mechanism/{body}",
            update_period=0.0, history_length=cfg.decimation,
            filter_prim_paths_expr=[f"{{ENV_REGEX_NS}}/{target}" for target in targets])
    if cameras and task["episode_config"]["task_type"] == "slice":
        from benchmark.backends.gsmini.sensors import configure_marker_motion, tactile_marker_motion, TactileObservationsCfg
        configure_marker_motion(cfg, target_path=cfg.scene.knife.prim_path + "/Piece",
                                target_offset=tuple(task["reset_contract"]["tool_grip_local_m"]),
                                pose_motion=True)

        @configclass
        class CuttingTactileObservationsCfg(TactileObservationsCfg):
            left_marker_motion = ObservationTermCfg(func=tactile_marker_motion,
                params={"sensor_name": "gsmini_left"})
            right_marker_motion = ObservationTermCfg(func=tactile_marker_motion,
                params={"sensor_name": "gsmini_right"})

        cfg.observations.tactile = CuttingTactileObservationsCfg()
    configure_task_lighting(cfg.scene, task)
    if not cameras:
        cfg.scene.agentview = cfg.scene.wristview = None
        cfg.scene.gsmini_left = cfg.scene.gsmini_right = None
        cfg.observations.vision = cfg.observations.tactile = None
    return cfg


class ExtraEnvironment:
    """Single-environment wrapper with explicit reset and shared joint actions.

    No autoreset or task-object controller is installed. The only nonrobot
    efforts are the documented springs, dampers and switch potential.
    """

    def __new__(cls, task, *args, **kwargs):
        if cls is ExtraEnvironment and is_extra_scene(task):
            from benchmark.tasks.extra.scenes import ExtraSceneEnvironment
            return ExtraSceneEnvironment(task, *args, **kwargs)
        return super().__new__(cls)

    def __init__(self, task, seed=0, *, device="cuda:0", cameras=True, recorded_contract=None):
        import torch
        from isaaclab.envs import ManagerBasedEnv
        from benchmark.backends.gsmini.environment import initialize_motion_runtime

        self.task = task
        cfg = make_extra_env_cfg(self.task, seed, device=device, cameras=cameras,
                                 recorded_contract=recorded_contract)
        self.env = ManagerBasedEnv(cfg=cfg)
        initialize_motion_runtime(self)
        self.scene, self.sim, self.cfg = self.env.scene, self.env.sim, self.env.cfg
        self._visual_surface_cache = None
        self.device, self.step_dt = self.env.device, self.env.step_dt
        self.num_envs, self.action_manager = 1, self.env.action_manager
        self.policy_evaluation = False
        self.episode = None
        self.expert_phase = 0
        self.extra_step_counter = 0
        self.action = torch.zeros_like(self.action_manager.action)
        self.progress = ExtraProgress(self.task)
        self.cutting = None
        if self.task["episode_config"]["task_type"] == "slice":
            if self.task["episode_config"]["shared_scene"]:
                from benchmark.tasks.extra.shared_cutting import SharedCuttingRuntime
                self.cutting = SharedCuttingRuntime(self)
            else:
                self.cutting = CuttingRuntime(self)
        self._resetting = False
        implementation = IMPLEMENTATIONS[self.task["episode_config"]["task_type"]]
        self.contact_runtime = (implementation.load("runtime")(self)
                                if implementation.runtime is not None else None)
        try:
            self._configure_cabinet_integrity()
            from benchmark.tasks.extra.visuals import apply_extra_materials
            apply_extra_materials(self)
            self.reset(seed=seed)
        except BaseException:
            from benchmark.backends.gsmini.execution import configure_shutdown
            configure_shutdown(self)
            self.env.close()
            raise

    def __getattr__(self, name):
        if name == "env":
            raise AttributeError(name)
        return getattr(self.env, name)

    def reset(self, *, seed=0):
        self.reset_validation = []

        def accept(poses):
            from benchmark.tasks.extra.interaction import check_reachability, inspect_reset
            from benchmark.tasks.extra.visuals import native_view_report

            self._apply_reset_layout(seed, poses)
            check = inspect_reset(self) if self.cutting is None else {"passed": True, "errors": []}
            check["agentview"] = native_view_report(self)
            check["passed"] &= check["agentview"]["passed"]
            failures = []
            if not check["agentview"]["passed"]:
                check["errors"].append("AgentView framing or operation-surface visibility failed")
            if check["passed"]:
                check["reachability"] = check_reachability(self)
                check["passed"] = check["reachability"]["passed"]
                failures = [r["waypoint"] for r in check["reachability"]["waypoints"]
                            if not r["reachable"]]
            self.reset_validation.append(check)
            if not check["passed"]:
                print(f"[EXTRA RESET REJECT] task={self.task['task_id']} seed={seed} "
                      f"errors={check['errors']} unreachable={failures}",flush=True)
            return check["passed"]

        try:
            sample_extra_reset(self.task, seed, reachable=accept)
        except RuntimeError as error:
            last = self.reset_validation[-1] if self.reset_validation else None
            raise RuntimeError(f"Extra task {self.task['task_id']} seed {seed}: {error}; "
                               f"last reset check={last}") from error
        return self.env.observation_manager.compute(), {"suite": "tac_extra", "task_id": self.task["task_id"],
            "seed": seed, "reset": deepcopy(self.reset_poses),
            "reset_attempts": sum("agentview" in row for row in self.reset_validation),
            "agentview_validated": self.reset_validation[-1]["agentview"]["passed"],
            "reset_validated": self.reset_validation[-1]["passed"]}

    def _apply_reset_layout(self, seed, poses):
        import torch
        from benchmark.scene.reset import robot_joint_defaults
        from benchmark.backends.gsmini.environment import _hold_current_arm_action

        self._resetting = True
        self.env.reset(seed=seed)
        if self.task["episode_config"]["task_type"] == "roll":
            from benchmark.tasks.extra.contact_assets import supported_roll_reset_poses
            poses = supported_roll_reset_poses(self, poses)
        if self.task["episode_config"]["task_type"] == "surface_inspection":
            from benchmark.tasks.extra.inspection import supported_reset_poses
            poses = supported_reset_poses(poses)
        if self.task["episode_config"]["task_type"] == "press_slide":
            from benchmark.tasks.extra.latch import supported_reset_poses
            poses = supported_reset_poses(poses)
        if self.task["episode_config"]["task_type"] == "stand":
            from benchmark.tasks.extra.placement import supported_reset_poses
            poses = supported_reset_poses(self, poses)
        robot = self.scene["robot"]
        joints = robot.data.default_joint_pos.clone()
        for name, value in robot_joint_defaults(self.task).items():
            joints[:, robot.joint_names.index(name)] = value
        robot.write_joint_state_to_sim(joints, torch.zeros_like(joints))
        robot.set_joint_position_target(joints)
        for name, spec in self.task["objects"].items():
            asset = self.scene[name]
            pose = poses[name]
            root = torch.tensor([pose["position"]+pose["quaternion_wxyz"]], device=self.device)
            root[:, :3] += self.scene.env_origins
            asset.write_root_pose_to_sim(root)
            asset.write_root_velocity_to_sim(torch.zeros((1, 6), device=self.device))
            if spec["asset_kind"] == "articulation":
                q = torch.zeros_like(asset.data.default_joint_pos)
                for joint, value in pose["joint_positions"].items():
                    q[:, asset.joint_names.index(joint)] = value
                asset.write_joint_state_to_sim(q, torch.zeros_like(q))
                target = torch.zeros_like(q)
                for joint, passive in spec["passive_actuators"].items():
                    target[:, asset.joint_names.index(joint)] = passive["target"]
                asset.set_joint_position_target(target)
        self.scene.write_data_to_sim()
        if self.contact_runtime is not None:
            from benchmark.tasks.extra.contact_runtime import reset_fixed_mounts
            reset_fixed_mounts(self, poses)
        if self.cutting is not None:
            self.cutting.reset()
        self.sim.forward()
        self.scene.update(0.0)
        self.scene.reset()
        self.action.zero_()
        _hold_current_arm_action(self, self.action)
        self.action[:, -1] = 1.0
        if self.cutting is not None:
            self.cutting.initialize_grasp()
            poses["knife"] = {"position": self.scene["knife"].data.root_pos_w[0].cpu().tolist(),
                              "quaternion_wxyz": self.scene["knife"].data.root_quat_w[0].cpu().tolist(),
                              "joint_positions": {}}
        for _ in range(round(1.0/self.step_dt)):
            self.env.step(self.action)
        if self.cutting is not None:
            extra_settle_steps = 0
            if self.task["episode_config"]["shared_scene"]:
                # Imported compliant foods can still roll after the common
                # one-second warmup. Hold the same physical grasp and wait;
                # never reset a moving food's pose or velocity to make it still.
                for _ in range(round(4.0/self.step_dt)):
                    speed = max(float(piece.data.root_lin_vel_w[0].norm()) for piece in self.cutting.pieces)
                    if speed <= self.task["goals"][0]["max_piece_speed_m_s"]:
                        break
                    self.env.step(self.action)
                    extra_settle_steps += 1
                self.shared_food_settle_steps = extra_settle_steps
            resting = self.cutting.validate_reset()
            self.reset_validation.append({"passed": True, "kind": "cutting_intact_settled_grasp",
                                          **({"extra_food_settle_steps":extra_settle_steps}
                                             if self.task["episode_config"]["shared_scene"] else {}),
                                          "resting": resting})
        self.initial_state = self._snapshot()
        self.seed_value = seed
        self.reset_poses = poses
        self.progress = ExtraProgress(self.task)
        self.extra_step_counter = 0
        if self.contact_runtime is not None:
            self.contact_runtime.reset()
        self._resetting = False

    def _configure_cabinet_integrity(self):
        """Cache authored attachment frames and mesh offsets, never state targets."""
        self._cabinet_frames = None
        if self.task["episode_config"]["task_type"] not in {"drawer", "door"}:
            return
        import numpy as np
        from pxr import Usd, UsdGeom, UsdPhysics
        from scipy.spatial.transform import Rotation
        from benchmark.catalog import object_asset

        asset = self.scene["mechanism"]
        stage = Usd.Stage.Open(str(object_asset(self.task["objects"]["mechanism"]["type"])))
        self._cabinet_frames = []
        self._cabinet_geometry_gap_m = 0.0
        bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "proxy", "guide"])
        for prim in stage.Traverse():
            if not prim.IsA(UsdPhysics.Joint):
                continue
            joint = UsdPhysics.Joint(prim)
            parents, children = joint.GetBody0Rel().GetTargets(), joint.GetBody1Rel().GetTargets()
            if not parents or not children:
                continue  # The world mount is checked against its requested reset pose.
            def rotation(value):
                return Rotation.from_quat([*value.GetImaginary(), value.GetReal()])
            r0, r1 = rotation(joint.GetLocalRot0Attr().Get()), rotation(joint.GetLocalRot1Attr().Get())
            linear = prim.IsA(UsdPhysics.PrismaticJoint)
            fixed = prim.IsA(UsdPhysics.FixedJoint)
            axis = np.eye(3)["XYZ".index(prim.GetAttribute("physics:axis").Get())] if not fixed else None
            self._cabinet_frames.append({
                "parent": asset.body_names.index(parents[0].name),
                "child": asset.body_names.index(children[0].name),
                "p0": np.array(joint.GetLocalPos0Attr().Get()),
                "p1": np.array(joint.GetLocalPos1Attr().Get()), "r0": r0, "r1": r1,
                "axis": axis, "fixed": fixed,
                "dof": asset.joint_names.index(prim.GetName()) if not fixed else None,
                "linear": linear,
            })
        # The hinge point must lie on both the visible panel and its collider.
        # A valid joint between empty body frames cannot certify this condition.
        root = stage.GetDefaultPrim().GetPath()
        for side in ("left", "right"):
            joint = UsdPhysics.RevoluteJoint(stage.GetPrimAtPath(root.AppendPath(f"sektion/door_{side}_joint")))
            body = stage.GetPrimAtPath(joint.GetBody1Rel().GetTargets()[0])
            pivot = np.array(joint.GetLocalPos1Attr().Get())
            for group in ("visuals", "collisions"):
                box = bounds.ComputeRelativeBound(body.GetChild(group), body).ComputeAlignedRange()
                low, high = np.array(box.GetMin()), np.array(box.GetMax())
                gap = float(np.linalg.norm(np.maximum(np.maximum(low-pivot, pivot-high), 0)))
                self._cabinet_geometry_gap_m = max(self._cabinet_geometry_gap_m, gap)

    def _cabinet_integrity_state(self):
        """Measure attachment residuals from native live link transforms."""
        import numpy as np
        from scipy.spatial.transform import Rotation

        asset = self.scene["mechanism"]
        positions = asset.data.body_pos_w[0].cpu().numpy()
        quaternions = asset.data.body_quat_w[0].cpu().numpy()
        if not np.isfinite(positions).all() or not np.isfinite(quaternions).all():
            raise RuntimeError("Non-finite cabinet attachment transforms")
        rotations = Rotation.from_quat(quaternions, scalar_first=True)
        position_error = angle_error = 0.0
        for frame in self._cabinet_frames:
            a, b = frame["parent"], frame["child"]
            r0, r1 = rotations[a]*frame["r0"], rotations[b]*frame["r1"]
            p0 = positions[a]+rotations[a].apply(frame["p0"])
            p1 = positions[b]+rotations[b].apply(frame["p1"])
            value = float(asset.data.joint_pos[0, frame["dof"]]) if frame["dof"] is not None else 0.0
            if not math.isfinite(value):
                raise RuntimeError("Non-finite cabinet joint position")
            if frame["linear"]:
                p0 += r0.apply(frame["axis"])*value
            position_error = max(position_error, float(np.linalg.norm(p0-p1)))
            if frame["fixed"] or frame["linear"]:
                angle_error = max(angle_error, float((r0.inv()*r1).magnitude()))
            else:
                axis0, axis1 = r0.apply(frame["axis"]), r1.apply(frame["axis"])
                angle_error = max(angle_error, math.acos(float(np.clip(np.dot(axis0, axis1), -1, 1))))
                expected = Rotation.from_rotvec(frame["axis"]*value)
                angle_error = max(angle_error, float((expected.inv()*r0.inv()*r1).magnitude()),
                                  math.acos(float(np.clip(abs(axis0[2]), 0, 1))))
        root = asset.data.root_pos_w[0].cpu().numpy()
        expected = np.array(self.reset_poses["mechanism"]["position"])+self.scene.env_origins[0].cpu().numpy()
        mount_error = float(np.linalg.norm(root-expected))
        q = self.reset_poses["mechanism"]["quaternion_wxyz"]
        expected_rotation = Rotation.from_quat(q, scalar_first=True)
        q = asset.data.root_quat_w[0].cpu().numpy()
        mount_angle = float((expected_rotation.inv()*Rotation.from_quat(q, scalar_first=True)).magnitude())
        config = self.task["success_config"]
        intact = (position_error <= config["max_attachment_error_m"]
                  and angle_error <= config["max_attachment_angle_rad"]
                  and mount_error <= config["max_mount_error_m"]
                  and mount_angle <= config["max_attachment_angle_rad"]
                  and self._cabinet_geometry_gap_m <= config["max_hinge_geometry_gap_m"])
        return {"cabinet_intact": bool(intact), "cabinet_attachment_error_m": position_error,
                "cabinet_attachment_angle_rad": angle_error, "cabinet_mount_error_m": mount_error,
                "cabinet_mount_angle_rad": mount_angle,
                "cabinet_hinge_geometry_gap_m": self._cabinet_geometry_gap_m}

    def _snapshot(self):
        from scipy.spatial.transform import Rotation

        obj = self.scene["mechanism"]
        data = obj.data
        hand = self.scene["robot"]
        hand_index = hand.body_names.index("panda_hand")
        def rotation(q):
            return Rotation.from_quat(q.cpu().tolist(), scalar_first=True)
        snapshot = {"position": data.root_pos_w[0].cpu().numpy().copy(),
                    "rotation": rotation(data.root_quat_w[0]),
                    "hand_rotation": rotation(hand.data.body_quat_w[0, hand_index])}
        if self.task["episode_config"]["target_joint"]:
            j = obj.joint_names.index(self.task["episode_config"]["target_joint"])
            snapshot["joint_position"] = float(data.joint_pos[0, j])
        return snapshot

    def read_task_state(self):
        if self.contact_runtime is not None and self.contact_runtime.initialized:
            return deepcopy(self.contact_runtime.last_sample)
        import numpy as np
        import torch
        from scipy.spatial.transform import Rotation

        def force(name):
            sensor = self.scene[name]
            values = sensor.data.force_matrix_w
            if values is None:
                raise RuntimeError(f"Missing filtered Extra contact data: {name}")
            return float(torch.linalg.vector_norm(values, dim=-1).sum())

        gel = sum(force(f"gsmini_{side}_contact") for side in ("left", "right"))
        case = sum(force(f"gsmini_{side}_case_contact") for side in ("left", "right"))
        state = {"gel_force_n": gel, "robot_force_n": gel+case}
        state.update({f"{side}_gel_force_n": force(f"gsmini_{side}_contact") for side in ("left","right")})
        state["gel_unfiltered_force_n"] = sum(float(torch.linalg.vector_norm(
            self.scene[f"gsmini_{side}_contact"].data.net_forces_w, dim=-1).sum()) for side in ("left", "right"))
        state["case_unfiltered_force_n"] = sum(float(torch.linalg.vector_norm(
            self.scene[f"gsmini_{side}_case_contact"].data.net_forces_w, dim=-1).sum()) for side in ("left", "right"))
        state["gel_contact_force_w_n"] = {side: self.scene[f"gsmini_{side}_contact"].data.force_matrix_w[0].cpu().tolist()
                                          for side in ("left", "right")}
        state["gel_friction_force_w_n"] = {side: gel_surface_data(self, side).friction_forces_w[0].cpu().tolist()
                                           for side in ("left", "right")}
        kind = self.task["episode_config"]["task_type"]
        obj = self.scene["mechanism"]
        now = self._snapshot()
        state.update(object_position_w_m=now["position"].tolist(),
                     object_quaternion_wxyz=obj.data.root_quat_w[0].cpu().tolist(),
                     tcp_position_w_m=self.scene["ee_frame"].data.target_pos_w[0,0].cpu().tolist(),
                     gripper_joint_positions=self.scene["robot"].data.joint_pos[0,-2:].cpu().tolist())
        if kind == "slice":
            state.update(self.cutting.metrics())
        if "joint_position" in now:
            j = obj.joint_names.index(self.task["episode_config"]["target_joint"])
            direction = self.task["episode_config"]["joint_direction"]
            state.update(joint_position=now["joint_position"], joint_speed=float(obj.data.joint_vel[0,j]),
                         joint_displacement=direction*(now["joint_position"]-self.initial_state["joint_position"]))
        if kind in {"drawer", "door"}:
            state.update(self._cabinet_integrity_state())
        if kind == "button":
            state["depth_m"] = -now["joint_position"]
        if kind in {"cap", "pivot"}:
            state["object_speed_m_s"] = float(torch.linalg.vector_norm(obj.data.root_lin_vel_w[0]))
        if kind == "cap":
            goal = self.task["goals"][0]
            holder = self.scene["holder"].data.root_pos_w[0].cpu().numpy()
            corners = np.array([[x,y,z] for x in (-0.017,0.017) for y in (-0.015,0.015)
                                for z in (goal["stem_bottom_local_m"],0.069)])
            bottom = float((now["rotation"].apply(corners)+now["position"])[:,2].min())
            state.update(withdrawal_m=float(now["position"][2]-self.initial_state["position"][2]),
                         clearance_m=float(bottom-holder[2]-goal["shoe_top_local_m"]),
                         holder_force_n=force("support_contact"))
        if kind == "pivot":
            relative = self.initial_state["rotation"].inv()*now["rotation"]
            current_grip = now["hand_rotation"].inv()*now["rotation"]
            reference = self.progress.grip_reference_xyzw
            slip_angle = (Rotation.from_quat(reference).inv()*current_grip).magnitude() if reference is not None else 0.0
            vector = relative.as_rotvec()
            state.update(pivot_rad=float(abs(vector[1])), off_axis_rad=float(np.linalg.norm(vector[[0,2]])),
                         relative_rotation_rad=float(slip_angle), grip_rotation_xyzw=current_grip.as_quat().tolist(),
                         table_force_n=force("support_contact"))
        if kind == "contour":
            side = max(range(2), key=lambda i: force(f"gsmini_{('left','right')[i]}_contact"))
            # The periodic surface sensor supplies shear only. Contact points
            # remain on the original physics-rate normal sensor.
            contacts = self.scene[f"gsmini_{('left','right')[side]}_contact"].data.contact_pos_w.reshape(-1, 3)
            valid = torch.isfinite(contacts).all(dim=-1)
            if not valid.any():
                return {**state, "path_bin": -1, "cross_track_m": 1.0}
            point = now["rotation"].inv().apply(contacts[valid].mean(dim=0).cpu().numpy()-now["position"])
            from benchmark.tasks.extra.contour import contour_centerline

            goal = self.task["goals"][0]
            x, y, _ = contour_centerline(goal)
            index = int(np.argmin(abs(x-point[0])))
            half_width = goal["path_geometry"]["half_width_m"]
            state.update(path_bin=index, cross_track_m=float(abs(abs(point[1]-y[index])-half_width)),
                         path_position_local_m=point.tolist())
        return state

    def step(self, action):
        if action is not self.action:
            self.action.copy_(action)
        observations, info = self.env.step(self.action)
        if self.cutting is not None:
            self.cutting.update()
        self.extra_step_counter += 1
        if self.contact_runtime is not None:
            result = deepcopy(self.progress.result)
        else:
            result = self.progress.update(self.read_task_state(), self.step_dt, sample_id=self.extra_step_counter)
        timed_out = (not self.policy_evaluation
                     and self.extra_step_counter*self.step_dt >= self.task["episode_config"]["timeout_s"])
        if self.task["episode_config"]["task_type"] == "slice" and timed_out:
            result = {**result, "success": False, "reason": "cutting episode timed out; reset required"}
            self.progress.result = result
        return observations, {**info, "task_success": result, "terminated": result["success"],
                              "truncated": timed_out}

    def close(self):
        if self.contact_runtime is not None:
            self.contact_runtime.close()
        self.env.close()

"""Shared task scene and environment configuration for expert collectors."""

from __future__ import annotations

from copy import deepcopy
from contextlib import ExitStack
from functools import lru_cache, partial, update_wrapper

from benchmark.catalog import candidate_names, object_asset


class PlanningFailed(RuntimeError):
    """No valid plan was found; no trajectory has been executed."""


def initialize_motion_runtime(env):
    """Initialize shared motion state before task-specific settings are applied."""
    env.compact_trajectory = False
    env.motion_free_settle_s = 0.2
    env.insertion_path_scale = 1.0
    env.motion_tracking_wait_s = 0.0
    env.motion_tracking_tolerance_rad = 0.05
    env.motion_insertion_tracking_tolerance_rad = 0.10
    env.grasp_reference = None
    env.grasp_center_local = None
    env.require_grasp_orientation = False
    env._collision_world_cache = None
    env.record_task_observations = None


class GSminiRuntimeMixin:
    """Initialize runtime state before Isaac constructs and resets the scene."""

    def __init__(self, *args, **kwargs):
        initialize_motion_runtime(self)
        super().__init__(*args, **kwargs)


def _set_planner_seed(planner, seed):
    """Reseed cuRobo's episode-dependent samplers without replacing captured buffers."""
    import torch
    from curobo._src.util.sampling.sequencer_halton import HaltonSequencer

    # reset_seed() only restores the original seed in the installed cuRobo.
    # Other samplers (LM IK, PRM and optimizer noise) use fixed config seeds.
    for solver in (planner.ik_solver, planner.trajopt_solver):
        core = solver.core
        buffer = core.seed_manager.action_sample_generator
        buffer.sequencer = HaltonSequencer(ndims=buffer.ndims, seed=seed)
        if buffer._sample_buffer is not None:
            buffer._sample_buffer.copy_(torch.as_tensor(
                buffer.sequencer.random(buffer._store_buffer),
                device=buffer._sample_buffer.device, dtype=buffer._sample_buffer.dtype))
            buffer._int_gen.manual_seed(seed)
            buffer._generator_initial_state = buffer._int_gen.get_state().clone()
        core.config.random_seed = seed


class GSminiCollectionSession:
    """Keep a task's environment and warmed planner alive across episodes."""

    def __init__(self, suite: str, task_id: int):
        self.task_key = (suite, task_id)
        self.resources = ExitStack()
        self.env = None
        self.planner = None
        self.planner_seed = None
        self._planner_signature = None
        self._planner_capacity = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        if self.env is not None:
            self.env.episode = None
        try:
            if self.planner is not None:
                self.planner.destroy()
        finally:
            self.resources.close()

    def reset(self, seed: int):
        env = self.env
        # Episode resources restore temporary candidate-object bindings.
        env.episode = None
        env.grasp_reference = None
        env.grasp_center_local = None
        env.expert_success_monitor = None
        env.inserting = False
        env.record_task_observations = None
        env.common_step_counter = env._sim_step_counter = 0
        if self.task_key[0] == "dynamic":
            from benchmark.tasks.dynamic.scene import prepare_dynamic_reset
            prepare_dynamic_reset(env, seed)
        env.reset(seed=seed)

    def acquire_planner(self, env, seed, world, *cache_worlds, **options):
        from benchmark.backends.gsmini.motion import _collision_cache_sizes, _create_motion_planner

        worlds = (world, *cache_worlds)
        versions = tuple(item._geometry_version for item in worlds)
        signature = (str(env.device), options, versions)
        capacity = _collision_cache_sizes(*worlds)
        if self.planner is not None and (
                signature != self._planner_signature
                or any(count > self._planner_capacity[kind] for kind, count in capacity.items())):
            # New geometry or larger caches can change pointers captured by cuRobo.
            previous, self.planner = self.planner, None
            previous.destroy()
        if self.planner is None:
            self.planner = _create_motion_planner(env, seed, world, *cache_worlds, **options)
            self.planner_seed = seed
            self._planner_signature, self._planner_capacity = signature, capacity
            self.planner.warmup(enable_graph=True, num_warmup_iterations=1)
        else:
            from curobo.types import ToolPoseCriteria
            from benchmark.backends.gsmini.workspace import update_collision_world

            self.planner.attachment_manager.detach()
            self.planner.update_tool_pose_criteria({"panda_hand": ToolPoseCriteria()})
            update_collision_world(self.planner, world)
            if self.task_key != ("precision", 0):
                _set_planner_seed(self.planner, seed)
                self.planner_seed = seed
            self.planner.reset_seed()
        return self.planner


def environment_contract(env, task: dict, *, suite: str) -> dict:
    """Record the task and observation/control settings used by this episode."""
    from benchmark.scene.cameras import camera_metadata
    from benchmark.contracts import (
        RECORDING_FORMAT, gripper_action_metadata, joint_action_metadata,
    )

    result = {"format": RECORDING_FORMAT,
              "suite": suite, "task_id": task["task_id"], "task_name": task["task_name"], "backend": "gsmini",
              "task_definition": deepcopy(task),
              "control_dt": env.step_dt, "physics_dt": env.cfg.sim.dt,
              "cameras": camera_metadata(env.cfg.scene),
              "joint_action": joint_action_metadata(env),
              "gripper_action": gripper_action_metadata(env)}
    if suite == "tac_dynamic":
        result["conveyor_reset"] = ("registered_rigid_body" if "conveyor" in env.scene.rigid_objects
                                    else "unregistered")
    return result




@lru_cache(maxsize=32)
def rigid_body_suffix(asset_type: str) -> str:
    """Return the unique enabled rigid-body path relative to its USD root."""
    from pxr import Usd, UsdPhysics

    stage = Usd.Stage.Open(str(object_asset(asset_type)))
    root = stage.GetDefaultPrim()
    bodies = [prim for prim in Usd.PrimRange(root)
              if prim.HasAPI(UsdPhysics.RigidBodyAPI)
              and UsdPhysics.RigidBodyAPI(prim).GetRigidBodyEnabledAttr().Get() is not False]
    if len(bodies) != 1:
        raise RuntimeError(f"Expected one rigid body in {asset_type}, found {len(bodies)}")
    return bodies[0].GetPath().pathString.removeprefix(root.GetPath().pathString)


def _configure_in_hand_joints(joint_positions: dict, task: dict) -> None:
    from benchmark.scene.reset import robot_joint_defaults

    joint_positions.pop("panda_finger_joint.*", None)
    joint_positions.update(robot_joint_defaults(task))


def _align_grasp_point_to_pads(env, point, midpoint):
    tcp = env.scene["ee_frame"].data.target_pos_w[:, 0]
    return point - (midpoint - tcp)


def _configure_task_scene_visuals(env, *, task) -> None:
    """Apply exposure while preserving authored Dynamic backgrounds and lights."""
    from benchmark.scene.visuals import apply_task_exposure_settings, hide_environment_visuals, replace_existing_lights

    if not task.get("scene_layout"):
        from pxr import Usd

        stage = env.sim.stage
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            replace_existing_lights(stage)
            hide_environment_visuals(stage)
    exposure_settings = apply_task_exposure_settings()
    print(f"[VISUALS] Task RTX exposure settings enabled: {exposure_settings}", flush=True)


def initialize_task_environment(resources, env, seed: int, *, task) -> None:
    """Set up and reset collection/evaluation environments in the same order."""
    from benchmark.backends.gsmini.execution import configure_shutdown

    resources.callback(env.close)
    _configure_task_scene_visuals(env, task=task)
    configure_shutdown(env)
    env.reset(seed=seed)


def _configure_expert_env_cfg(cfg, seed: int, task: dict | None = None) -> None:
    cfg.scene.num_envs = 1
    cfg.seed = seed
    cfg.episode_length_s = 90.0
    cfg.events.reset_object_position = None
    cfg.commands = None
    cfg.rewards = None
    cfg.curriculum = None
    # A close surface must reach Taxim with its measured depth. Keep the optical
    # gel calibration independent of the camera's near clipping plane.
    near_m = (task or {}).get("episode_config", {}).get("gsmini_camera_near_m")
    if near_m is not None:
        for sensor in (cfg.scene.gsmini_left, cfg.scene.gsmini_right):
            camera = sensor.sensor_camera_cfg
            camera.clipping_range = (near_m, camera.clipping_range[1])


def _configure_dynamic_env_cfg(cfg, seed: int, task: dict, stage, paths, root_pose, *,
                               conveyor_reset) -> None:
    """Bind an expert config to the authored conveyor scene."""
    import isaaclab.sim as sim_utils
    from isaaclab.assets import RigidObjectCfg
    from pxr import Usd
    from benchmark.scene.visuals import configure_task_lighting
    from benchmark.scene.cameras import configure_rgb_cameras

    _configure_expert_env_cfg(cfg, seed, task)
    cfg.sim.create_stage_in_memory = False
    # The lift task's world-height drop threshold assumes its own table origin.
    # Dynamic collectors use their measured grasp and insertion checks instead.
    cfg.terminations.object_dropping = None
    cfg.observations.policy = None
    cfg.scene.table = None
    cfg.scene.plane = None
    # Reused USD robots need the same physics overrides as freshly spawned ones.
    # Keep these edits in the session layer, as with the conveyor setup.
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        sim_utils.modify_rigid_body_properties(
            paths["robot"], cfg.scene.robot.spawn.rigid_props, stage=stage)
        sim_utils.modify_articulation_root_properties(
            paths["robot"], cfg.scene.robot.spawn.articulation_props, stage=stage)
    cfg.scene.robot.spawn = None
    cfg.scene.robot.prim_path = paths["robot"]
    configure_rgb_cameras(cfg.scene, paths["robot"], suite="tac_dynamic")
    cfg.scene.robot.init_state.pos = paths["_robot_pose"][0]
    cfg.scene.robot.init_state.rot = paths["_robot_pose"][1]

    for name in ("object", "fixture", "platform", "source_holder"):
        if name == "source_holder" and not paths[name]:
            continue
        position, quaternion = root_pose(stage, paths[name])
        setattr(cfg.scene, name, RigidObjectCfg(
            prim_path=paths[name],
            init_state=RigidObjectCfg.InitialStateCfg(pos=position, rot=quaternion),
            spawn=None,
        ))
    conveyor_path = "/World/ConveyorBeltPhysics"
    if conveyor_reset not in ("registered_rigid_body", "unregistered"):
        raise ValueError(f"Unknown conveyor reset mode {conveyor_reset!r}")
    if conveyor_reset == "registered_rigid_body":
        position, quaternion = root_pose(stage, conveyor_path)
        cfg.scene.conveyor = RigidObjectCfg(
            prim_path=conveyor_path, spawn=None,
            init_state=RigidObjectCfg.InitialStateCfg(pos=position, rot=quaternion))
    configure_task_lighting(cfg.scene, task)


def _remap_robot_paths(scene, names, robot_path: str) -> None:
    """Bind robot-relative sensors and target frames to an authored scene robot."""
    for name in names:
        entity = getattr(scene, name)
        entity.prim_path = entity.prim_path.replace("{ENV_REGEX_NS}/Robot", robot_path)
        if name == "ee_frame":
            for frame in entity.target_frames:
                frame.prim_path = frame.prim_path.replace("{ENV_REGEX_NS}/Robot", robot_path)


def _hold_current_arm_action(env, action) -> None:
    """Keep task-specific reset joints through non-motion simulation steps."""
    arm = env.action_manager.get_term("arm_action")
    joint_ids, _ = env.scene["robot"].find_joints(
        arm.cfg.joint_names, preserve_order=arm.cfg.preserve_order,
    )
    action[:, :arm.action_dim] = arm.position_actions(
        env.scene["robot"].data.joint_pos[:, joint_ids],
    )


def reset_tabletop_task(env, task: dict, *, seed: int):
    """Apply the shared tabletop reset and return a command holding measured arm joints."""
    import torch
    from benchmark.scene.reset import reset_event

    reset_event(env, [0], task, seed=seed)
    action = torch.zeros_like(env.action_manager.action)
    _hold_current_arm_action(env, action)
    return action


def _make_env_cfg(seed: int, task: dict, *, recorded_contract=None):
    """Build the shared task scene from catalog assets and reset poses."""
    import isaaclab.sim as sim_utils
    from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
    from benchmark.scene.reset import sample_reset
    from benchmark.scene.visuals import visual_material_cfg
    from benchmark.backends.gsmini.sensors import FrankaGsminiLiftEnvCfg

    cfg = FrankaGsminiLiftEnvCfg()
    _configure_expert_env_cfg(cfg, seed, task)
    if any(goal["relationship"] == "retrieved_from" for goal in task.get("goals", ())):
        cfg.sim.enable_scene_query_support = True
    # Keep task RGB/tactile observations; remove the inherited cube-lift terms.
    cfg.observations.policy = None
    fixture = task["fixtures"]["living_room_table"]
    cfg.scene.table = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=fixture["initial_pose"], rot=fixture["initial_quat"]),
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(object_asset(fixture["type"])), scale=tuple(fixture["scale"])),
    )
    cfg.scene.robot.init_state.pos = tuple(task["robot_base_pos"])
    cfg.scene.robot.init_state.rot = tuple(task["robot_base_ori"])
    episode = task.get("episode_config", {})
    robot_spawn = cfg.scene.robot.spawn
    housing_offsets = episode.get("gsmini_housing_rest_offsets_m")
    if housing_offsets:
        from benchmark.backends.gsmini.geometry import spawn_with_housing_rest_offsets

        robot_spawn.func = update_wrapper(
            partial(spawn_with_housing_rest_offsets, spawner=robot_spawn.func, offsets_m=housing_offsets),
            spawn_with_housing_rest_offsets)
    if gel_compliance := episode.get("gsmini_gel_compliance"):
        from benchmark.backends.gsmini.geometry import spawn_with_gel_compliance

        robot_spawn.func = update_wrapper(
            partial(spawn_with_gel_compliance, spawner=robot_spawn.func, compliance=gel_compliance),
            spawn_with_gel_compliance)
    object_name = task["obj_of_interest"][0]
    contract = task.get("reset_contract") or {}
    if contract.get("mode") in {"blind_permutation", "exchange_layout", "ball_sorting"}:
        contact_names = candidate_names(task)
    else:
        contact_names = (object_name,)
    solver = episode.get("held_payload_solver_iterations")
    poses = sample_reset(task, seed)

    def object_cfg(name):
        spec = task["objects"][name]
        pose = poses[name]
        rigid_props = {field: spec[field] for field in (
            "linear_damping", "angular_damping") if field in spec}
        if solver is not None and name in contact_names:
            rigid_props.update(solver_position_iteration_count=solver["position"],
                               solver_velocity_iteration_count=solver["velocity"])
        spawn = sim_utils.UsdFileCfg(
            usd_path=str(object_asset(spec["type"])), scale=tuple(spec["scale"]),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(**rigid_props) if rigid_props else None,
            visual_material=visual_material_cfg(task, spec))
        if "_eval_object_scale" in task:
            from benchmark.scene.collision_geometry import spawn_scaled_usd
            spawn.func = update_wrapper(
                partial(spawn_scaled_usd, collision_scale=task["_eval_object_scale"]), spawn_scaled_usd)
        return RigidObjectCfg(
            prim_path=f"{{ENV_REGEX_NS}}/{name}",
            init_state=RigidObjectCfg.InitialStateCfg(
                pos=pose["position"], rot=pose["quaternion_wxyz"]),
            spawn=spawn,
        )

    cfg.scene.object = object_cfg(object_name)
    for name in task["objects"]:
        if name != object_name:
            setattr(cfg.scene, name, object_cfg(name))
    if contract.get("mode") == "in_hand":
        _configure_in_hand_joints(cfg.scene.robot.init_state.joint_pos, task)
    from benchmark.scene.visuals import configure_task_lighting

    configure_task_lighting(cfg.scene, task)
    filters = [f"{{ENV_REGEX_NS}}/{name}{rigid_body_suffix(task['objects'][name]['type'])}"
               for name in contact_names]
    if recorded_contract is not None:
        from benchmark.contracts import configure_recorded_environment
        configure_recorded_environment(cfg, recorded_contract)
    from benchmark.backends.gsmini.sensors import configure_contact_sensors
    configure_contact_sensors(cfg, filters, marker_target_path=(
        cfg.scene.object.prim_path + rigid_body_suffix(task['objects'][object_name]['type'])))
    return cfg

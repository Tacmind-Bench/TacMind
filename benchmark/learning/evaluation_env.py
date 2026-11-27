"""Policy rollout environments reuse the collectors' task, reset and physics contracts."""

from contextlib import ExitStack, contextmanager

from benchmark.catalog import is_extra_scene, is_tabletop_task
from benchmark.backends.gsmini.episode import prepare_tabletop_episode
from benchmark.backends.gsmini.environment import GSminiRuntimeMixin
from benchmark.scene.perturbations import EvalPerturbationSpec, perturb_task


def clip_policy_target(target, arm_limits):
    """Clip physical joint targets in action order and the continuous gripper command."""
    import torch

    lower, upper = arm_limits.unbind(dim=-1)
    return torch.cat((target[..., :-1].clamp(lower, upper), target[..., -1:].clamp(-1, 1)), dim=-1)


def set_policy_action(target, action, arm):
    """Apply feasible physical targets and return the targets sent to the controller."""
    import torch

    target = target.to(action)
    if target.shape != action.shape or not torch.isfinite(target).all():
        raise ValueError("Policy actions must contain one finite target per action dimension")
    applied = clip_policy_target(target, arm.position_limits)
    action[:, :-1] = arm.position_actions(applied[:, :-1])
    action[:, -1] = applied[:, -1]
    return applied


def policy_goal_after_step(env, monitor, *, extra_environment):
    """Use the goal captured before an Isaac Lab reset, or score the live scene."""
    if not extra_environment and env.policy_terminal_goal_status is not None:
        return env.policy_terminal_goal_status
    return monitor.update()


class PolicyEvaluationSession:
    """Construct a fresh scene for each episode in the running simulator."""

    def __init__(self, app, task, suite, recorded_contract, *, perturbation, device="cuda:0"):
        self.app, self.task, self.suite = app, task, suite
        self.device = device
        self.extra_environment = suite == "tac_extra" and not is_tabletop_task(task)
        self.recorded_contract = recorded_contract
        self.perturbation = perturbation

    @classmethod
    def from_recording(cls, app, contract, *, perturbation=EvalPerturbationSpec(), device="cuda:0"):
        """Use the resolved task definition and its recorded simulation settings."""
        suite = contract["suite"]
        task = perturb_task(contract["task_definition"], suite, perturbation)
        return cls(app, task, suite, contract, perturbation=perturbation, device=device)

    def start_monitor(self, env, max_steps):
        """Start scoring after scene preparation and report how many steps it took."""
        from benchmark.tasks.success import TaskSuccessMonitor

        monitor = TaskSuccessMonitor(env, self.task, suite=self.suite)
        initialization_steps = None if self.extra_environment else env.start_policy_episode(monitor, max_steps)
        return monitor, initialization_steps

    @contextmanager
    def episode(self, seed):
        with _policy_environment(self, seed) as (env, action):
            if self.extra_environment:
                env.policy_evaluation = True
            try:
                yield env, action
            finally:
                env.policy_success_monitor = None
                if self.extra_environment:
                    env.policy_evaluation = False


class PolicyEvaluationMixin(GSminiRuntimeMixin):
    """Preserve the final physical goal state across IsaacLab's automatic reset."""

    def __init__(self, *args, **kwargs):
        self.policy_success_monitor = None
        self.policy_terminal_goal_status = None
        super().__init__(*args, **kwargs)

    def start_policy_episode(self, monitor, max_steps):
        initialization_steps = int(self.episode_length_buf[0].item())
        self.episode_length_buf.zero_()
        self.cfg.episode_length_s = max_steps * self.step_dt
        self.policy_success_monitor = monitor
        self.policy_terminal_goal_status = None
        return initialization_steps

    def _reset_idx(self, env_ids):
        monitor = self.policy_success_monitor
        if monitor is not None and len(env_ids):
            self.policy_terminal_goal_status = monitor.update()
        return super()._reset_idx(env_ids)


def _prepare_dynamic_episode(env, app, task, seed, reset, paths):
    from benchmark.tasks.dynamic.episode import dynamic_motion_planner, dynamic_planner_options, prepare_dynamic_episode
    from benchmark.tasks.dynamic.scene import dynamic_payload_task, _dynamic_obstacle_paths

    action = prepare_dynamic_episode(env, app, task, dynamic_payload_task(task), reset, paths)
    if task["episode_config"]["in_hand_reset"]:
        from benchmark.tasks.dynamic.gsmini import _wait_for_dynamic_target

        with dynamic_motion_planner(env, seed, _dynamic_obstacle_paths(paths),
                                    **dynamic_planner_options(task["task_id"])) as planner:
            _wait_for_dynamic_target(env, app, planner, action, task)
    return action


@contextmanager
def _policy_environment(session, seed):
    app, task, suite = session.app, session.task, session.suite
    recorded_contract = session.recorded_contract
    if session.extra_environment:
        from benchmark.tasks.extra.environment import ExtraEnvironment
        from benchmark.backends.gsmini.execution import configure_shutdown
        if not is_extra_scene(task):
            from isaaclab.sim import create_new_stage
            create_new_stage()
        env = ExtraEnvironment(task, seed=seed, device=session.device, recorded_contract=recorded_contract)
        with ExitStack() as resources:
            resources.callback(env.close)
            configure_shutdown(env)
            resources.callback(env.sim.stop)
            env.evaluation_perturbation = {}
            yield env, env.action
        return
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.sim import create_new_stage
    from benchmark.backends.gsmini.environment import initialize_task_environment, _make_env_cfg

    class PolicyEvaluationEnv(PolicyEvaluationMixin, ManagerBasedRLEnv):
        pass

    from benchmark.learning.perturbation_scene import evaluation_lighting, configure_eval_camera
    from benchmark.scene.cameras import camera_metadata

    look = session.perturbation
    with ExitStack() as resources:
        if suite != "tac_dynamic":
            create_new_stage()
        if suite == "tac_dynamic":
            from benchmark.tasks.dynamic import scene as dynamic
            from benchmark.tasks.dynamic.episode import make_dynamic_environment_config
            reset = dynamic.sample_dynamic_reset(task, seed)
            _, paths, cfg = make_dynamic_environment_config(
                app, task, reset, seed, recorded_contract=recorded_contract)
        elif is_tabletop_task(task):
            from benchmark.expert.tabletop import make_tabletop_environment_config
            cfg = make_tabletop_environment_config(seed, task, recorded_contract=recorded_contract)
        else:
            cfg = _make_env_cfg(seed, task, recorded_contract=recorded_contract)
        cfg.sim.device = session.device
        orbit = None
        if look.camera:
            plane_z = (float(cfg.scene.platform.init_state.pos[2]) +
                       float(task["episode_config"]["platform_size_m"][2]) / 2 -
                       float(cfg.scene.robot.init_state.pos[2]) if suite == "tac_dynamic" else
                       float(task["workspace_offset"][2]) - float(cfg.scene.robot.init_state.pos[2]))
            orbit = configure_eval_camera(cfg.scene, suite, look, look_at_z=plane_z)
        if suite == "tac_dynamic":
            from benchmark.tasks.dynamic.episode import DynamicRuntimeMixin

            class DynamicEvaluationEnv(DynamicRuntimeMixin, PolicyEvaluationEnv):
                pass

            env = DynamicEvaluationEnv(cfg=cfg, dynamic_task=task)
        else:
            env = PolicyEvaluationEnv(cfg=cfg)
        initialize_task_environment(resources, env, seed, task=task)
        resources.callback(env.sim.stop)
        lighting = None
        if look.lighting:
            lighting = resources.enter_context(evaluation_lighting(
                env.sim.stage, look, authored_lights=bool(task.get("scene_layout"))))
        geometry = {"objects": {name: {key: value for key, value in info.items() if key in ("type", "scale")}
                                for name, info in task.get("objects", {}).items()}}
        if suite == "tac_dynamic":
            geometry["episode"] = {key: value for key, value in task["episode_config"].items()
                if key.endswith(("_scale", "_mass_kg", "_density")) or key in
                ("platform_size_m", "goal_offset_in_fixture_m", "source_payload_offset_m")}
        env.evaluation_perturbation = {**look.to_dict(), "agentview_orbit": orbit,
            "geometry": geometry,
            "lighting_runtime": lighting, "cameras": camera_metadata(env.cfg.scene)}
        if suite == "tac_dynamic":
            dynamic.bind_dynamic_reset(env, task, reset, paths)
            action = _prepare_dynamic_episode(env, app, task, seed, reset, paths)
        else:
            action, _ = prepare_tabletop_episode(env, app, task, seed)
        yield env, action

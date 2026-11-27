"""Physical tabletop episode preparation shared by collection and evaluation."""

from benchmark.catalog import is_tabletop_task


def prepare_tabletop_episode(env, app, task, seed, *, after_reset=None):
    """Reset and settle the scene, returning its action and in-hand orientation."""
    from benchmark.backends.gsmini.environment import reset_tabletop_task
    from benchmark.backends.gsmini.execution import hold

    in_hand = (task.get("reset_contract") or {}).get("mode") == "in_hand"
    if is_tabletop_task(task):
        from benchmark.expert.tabletop import settle_tabletop_scene
        settle = settle_tabletop_scene
    else:
        from benchmark.backends.gsmini.execution import settle_scene
        settle = settle_scene
    action = reset_tabletop_task(env, task, seed=seed)
    if after_reset is not None:
        after_reset()
    initial_quaternion = None
    if in_hand:
        from benchmark.expert.tabletop import _initialize_in_hand
        env.sim.forward()
        env.scene.update(0.0)
        initial_quaternion = _initialize_in_hand(env, task)
        action[:, -1] = -1.0
        hold(env, app, action, 0.5)
    else:
        action[:, -1] = 1.0
        settle(env, app, action, task)
    return action, initial_quaternion

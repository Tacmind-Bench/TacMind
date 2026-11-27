"""Native model/data adapters, imported only inside each model's environment."""
from contextlib import contextmanager


def on_main_process(function):
    """Run a shared-file operation once and propagate failures to all ranks."""
    import torch.distributed as dist

    if not dist.is_initialized():
        return function()
    error, result = None, None
    if dist.get_rank() == 0:
        try:
            result = function()
        except Exception as exc:
            error = exc
    status = [None if error is None else f"{type(error).__name__}: {error}"]
    dist.broadcast_object_list(status, src=0)
    if error is not None:
        raise error
    if status[0] is not None:
        raise RuntimeError(status[0])
    return result


@contextmanager
def temporary_attribute(target, name, value):
    """Restore a native attribute after a scoped override, including on failure."""
    original = getattr(target, name)
    setattr(target, name, value)
    try:
        yield
    finally:
        setattr(target, name, original)


def joint_action_statistics(dataset, running_stats, transform_actions):
    """Compute normalization statistics over the same clamped horizons as the loader."""
    import numpy as np

    accumulators = {key: running_stats() for key in ("state", "actions")}
    for episode in dataset.arrays.values():
        state, actions = episode["state"], episode["action"]
        accumulators["state"].update(state)
        frames = np.arange(len(actions))
        for offset in range(dataset.horizon):
            indices = np.minimum(frames + offset, len(actions) - 1)
            transformed = transform_actions(dict(state=state, actions=actions[indices, None].copy()))
            accumulators["actions"].update(transformed["actions"][:, 0])
    return {key: value.get_statistics() for key, value in accumulators.items()}

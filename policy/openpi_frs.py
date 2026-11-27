"""Current-action FRS for the unmodified native OpenPi PyTorch sampler."""
import torch

from policy.adapters import temporary_attribute


@torch.no_grad()
def sample_actions(model, device, observation, noise=None, num_steps=10):
    """Sample now, reverse that normalized action, then sample from its noise.

    Capture the native sampler's observation context so all three passes use
    exactly the same image/language cache, state and action coordinates.
    No action or cache is carried over from an earlier control step.
    """
    if type(num_steps) is not int or num_steps < 1:
        raise ValueError("FRS num_steps must be a positive integer")
    denoise = model.denoise_step
    context = None
    calls = 0

    def capture(state, prefix_pad_masks, past_key_values, x_t, timestep):
        nonlocal context, calls
        context = (state, prefix_pad_masks, past_key_values)
        calls += 1
        return denoise(*context, x_t, timestep)

    with temporary_attribute(model, "denoise_step", capture):
        candidate = model.sample_actions(device, observation, noise=noise, num_steps=num_steps)
    if context is None or calls != num_steps:
        raise RuntimeError("Native OpenPi sampler no longer matches the FRS Euler contract")

    value = candidate
    for reverse in (True, False):
        dt = torch.tensor((1.0 if reverse else -1.0) / num_steps, dtype=torch.float32, device=device)
        time = torch.tensor(0.0 if reverse else 1.0, dtype=torch.float32, device=device)
        for _ in range(num_steps):
            value = value + dt * denoise(*context, value, time.expand(len(value)))
            time += dt
    return value

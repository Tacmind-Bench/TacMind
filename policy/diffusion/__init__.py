"""Diffusion Policy rollout for checkpoints that execute their saved action prefix."""
from policy.processed import ProcessedPolicy


class ChunkDiffusionPolicy(ProcessedPolicy):
    """Execute a native DP prefix using its saved action processors."""

    @property
    def needs_observation(self):
        """Whether this tick belongs to the next prediction's observation window."""
        from lerobot.utils.constants import ACTION

        return len(self.policy._queues[ACTION]) < self.policy.config.n_obs_steps

    def _select_action(self, batch):
        from lerobot.utils.constants import ACTION

        action = self.policy._queues[ACTION].popleft() if batch is None else self.policy.select_action(batch)
        return self.postprocessor(action)

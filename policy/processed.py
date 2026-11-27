"""Shared inference lifecycle and temporal ensembling for LeRobot rollouts."""


class TemporalEnsembler:
    """Maintain the exponentially weighted average of overlapping action chunks."""

    def __init__(self, coefficient, horizon, *, float64=False):
        import torch

        self.chunk_size = horizon
        offsets = torch.arange(horizon, dtype=torch.float64 if float64 else torch.long)
        self.ensemble_weights = torch.exp(-coefficient * offsets)
        self.ensemble_weights_cumsum = self.ensemble_weights.cumsum(0)
        self._max_counts = torch.arange(horizon - 1, 0, -1).unsqueeze(-1)
        self.reset()

    def reset(self):
        self._pending = None
        self._chunks = 0

    def update(self, actions):
        import torch

        device = actions.device
        weights = self.ensemble_weights = self.ensemble_weights.to(device)
        totals = self.ensemble_weights_cumsum = self.ensemble_weights_cumsum.to(device)
        if self._pending is None:
            combined = actions.clone()
        else:
            # The furthest slot has one prior prediction, with one more for each
            # earlier slot until reaching the number of chunks seen this episode.
            self._max_counts = self._max_counts.to(device)
            counts = self._max_counts.clamp(max=self._chunks)
            self._pending.mul_(totals[counts - 1])
            self._pending.add_(actions[:, :-1] * weights[counts])
            self._pending.div_(totals[counts])
            combined = torch.cat((self._pending, actions[:, -1:]), dim=1)
        self._pending = combined[:, 1:]
        self._chunks += 1
        return combined[:, 0]


class ProcessedPolicy:
    needs_observation = True

    def __init__(self, policy, preprocessor, postprocessor):
        self.policy, self.preprocessor, self.postprocessor = policy, preprocessor, postprocessor
        self.image_keys = tuple(policy.config.image_features)
        self.views = tuple(key.removeprefix("observation.images.") for key in self.image_keys)
        self.reset()

    def reset(self):
        self.policy.reset()
        self.preprocessor.reset()
        self.postprocessor.reset()

    def select_action(self, observation):
        import torch

        with torch.inference_mode():
            batch = None
            if self.needs_observation:
                if self.policy.training:
                    self.policy.eval()
                batch = self.preprocessor(observation)
            return self._select_action(batch)

    def _select_action(self, batch):
        """Return absolute targets; batch is None when consuming a cached action."""
        raise NotImplementedError

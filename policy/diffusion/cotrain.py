"""Execute task-conditioned DP chunks in absolute joint space."""
import torch
from lerobot.policies.utils import populate_queues
from lerobot.utils.constants import ACTION, OBS_ENV_STATE, OBS_IMAGES, OBS_STATE

from policy.processed import ProcessedPolicy, TemporalEnsembler


class RelativeDiffusion(ProcessedPolicy):
    def __init__(self, policy, preprocessor, postprocessor, *, task_index, task_count, coefficient):
        self.condition = torch.eye(task_count, dtype=torch.float32)[task_index]
        self.ensemble = TemporalEnsembler(coefficient, policy.config.n_action_steps)
        super().__init__(policy.eval(), preprocessor, postprocessor)

    def reset(self):
        super().reset()
        self.ensemble.reset()

    @torch.inference_mode()
    def select_action(self, observation):
        anchor = observation[OBS_STATE][..., :7].clone()
        batch = dict(self.preprocessor({**observation, OBS_ENV_STATE: self.condition}))
        batch.pop(ACTION, None)  # The inference processor can emit an empty action field.
        if self.image_keys:
            batch[OBS_IMAGES] = torch.stack([batch[key] for key in self.image_keys], dim=-4)
        self.policy._queues = populate_queues(self.policy._queues, batch)
        # LeRobot extracts the executable prefix beginning at the current observation.
        chunk = self.policy.predict_action_chunk(batch)
        targets = self.postprocessor(chunk).clone()
        targets[..., :7] += anchor.to(targets)
        return self.ensemble.update(targets)

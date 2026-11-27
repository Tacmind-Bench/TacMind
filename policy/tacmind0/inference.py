"""Maintain per-tick tactile history and invoke the native VTLA inference service."""

from policy.data import native_state
from policy.tacmind0.experiment import build_experiment
from policy.tacmind0.representation import VIEWS, require_inference_checkpoint


class TacMind0Inference:
    def __init__(self, cfg, checkpoint):
        require_inference_checkpoint(checkpoint)
        self.exp = build_experiment(cfg, checkpoint)
        self.exp._initialize_inference_runtime()
        self.service = self.exp.inference_config
        self.action_precision = None
        if self.service.action_backend == "tensorrt":
            from policy.tacmind0.tensorrt_precision import configure
            self.action_precision = configure(self.service.model)
            compute_prefix = self.service.model._compute_prefix_cache

            def contiguous_prefix(**kwargs):
                cache, hidden = compute_prefix(**kwargs)
                # VLM keys/values are transposed views. TensorRT needs linear
                # inputs; copy once per observation, shared by all FRS passes.
                for layer in cache.layers[:len(self.service.model.model.action_expert.layers)]:
                    layer.keys = layer.keys.contiguous()
                    layer.values = layer.values.contiguous()
                return cache, hidden

            self.service.model._compute_prefix_cache = contiguous_prefix
        self.service.model.eval()
        self.native_frs = False
        self.reset()

    def enable_frs(self):
        """Reverse and denoise the action freshly sampled from this observation."""
        if self.native_frs:
            return
        if self.frs is not None:
            raise ValueError("Native FRS cannot be combined with Tac-FRS")
        if not self.service.use_absolute_action:
            raise ValueError("Native FRS currently requires an observation-relative Policy with physical action output")
        sample_flow = self.service.model._sample_action_flow

        def refine_current_action(noise, **flow):
            if flow.get("reverse", False):
                raise ValueError("Current-action FRS does not accept an external reference action")
            # All three passes use this observation's prefix cache. Keep the
            # candidate in model space, without a physical-space clipping round trip.
            action = sample_flow(noise, **flow)
            latent = sample_flow(action.to(dtype=noise.dtype), **dict(flow, reverse=True))
            return sample_flow(latent.to(dtype=noise.dtype), **flow)

        self.service.model._sample_action_flow = refine_current_action
        self.native_frs = True
        self.reset()

    def reset(self):
        from tacmind0.tactile.preprocessing import MarkerHistory
        from tacmind0.tac_frs.stream import PhaseHistory

        self.frs = self.service.tac_frs_runtime
        self.phase = PhaseHistory() if self.frs is not None else None
        self.history = self.phase.history if self.phase is not None else MarkerHistory()
        self.step = 0

    def observe(self, sample):
        left, right = (sample[view] for view in VIEWS)
        if self.phase is not None:
            self.phase.append(self.frs, left, right, self.step)
        else:
            self.history.append(left, right, frame_index=self.step)
        self.step += 1

    def infer(self, sample):
        from PIL import Image

        data = dict(
            images=[
                Image.fromarray(sample[view]) for view in ("agentview", "wristview")
            ],
            prompt=sample["prompt"],
            state=native_state(sample["state"]),
            tactile_pixel_values=self.history.tensor().unsqueeze(0),
            # Use the training recipe's robot label in the tokenized prompt.
            meta_data=self.exp.data_config.dataset_metadata(),
        )
        if self.phase is not None:
            data.update(sampling_mode="tac_frs", tac_frs_latent=self.phase.latent)
        actions = self.service._predict(data)
        if self.native_frs:
            import numpy as np
            chunk = np.asarray(actions, dtype=np.float32)
            expected = (self.service.model.model.config.chunk_size, 8)
            if chunk.shape != expected or not np.isfinite(chunk).all():
                raise ValueError(f"Native FRS requires finite physical action chunks with shape {expected}")
        return actions

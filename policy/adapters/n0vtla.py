"""N0-VTLA native PyTorch trainer with a portable TacMind episode loader."""
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from policy.adapters import joint_action_statistics
from policy.checkpoint import bind_checkpoint
from policy.config import cameras
from policy.data import EpisodeDataset


@dataclass(frozen=True)
class Inputs:
    tactile_keys: tuple[str, str] = ("tactile_a", "tactile_b")

    def __call__(self, sample):
        image = dict(base_0_rgb=sample["agentview"], left_wrist_0_rgb=sample["wristview"],
                     right_wrist_0_rgb=np.zeros_like(sample["agentview"]))
        mask = dict(base_0_rgb=np.True_, left_wrist_0_rgb=np.True_, right_wrist_0_rgb=np.False_)
        for source, target in zip(("gsmini_left", "gsmini_right"), self.tactile_keys, strict=True):
            image[target] = sample[source]
            image[target + ".baseline"] = sample[source + ".baseline"]
            mask[target] = mask[target + ".baseline"] = np.True_
        result = dict(state=sample["state"], image=image, image_mask=mask, prompt=sample["prompt"])
        if "actions" in sample:
            result["actions"] = sample["actions"]
        return result


@dataclass(frozen=True)
class Outputs:
    def __call__(self, data):
        return {"actions": np.asarray(data["actions"])[..., :8]}


@dataclass(frozen=True)
class DataFactory:
    norm_stats: dict
    tactile_keys: tuple[str, str] = ("tactile_a", "tactile_b")

    def create(self, assets_dirs, model_config):
        from n0vtla import transforms
        from n0vtla.training.config import DataConfig, ModelTransformFactory

        # The native joint recipes learn arm deltas, leaving the gripper absolute.
        # TacMind stores absolute targets, so convert before computing/using stats
        # and invert after native unnormalization at inference.
        mask = transforms.make_bool_mask(7, -1)
        data_transforms = transforms.Group(inputs=[Inputs(self.tactile_keys)], outputs=[Outputs()]).push(
            inputs=[transforms.DeltaActions(mask)], outputs=[transforms.AbsoluteActions(mask)])
        return DataConfig(
            repo_id="tacmind", asset_id="tacmind", norm_stats=self.norm_stats,
            data_transforms=data_transforms,
            model_transforms=ModelTransformFactory()(model_config),
            use_quantile_norm=model_config.pi05,
        )


def make_config(cfg, stats):
    from n0vtla.training.config import get_config

    base = get_config("sim_single_arm_tactile")
    model = replace(base.model, **{"action_horizon": cfg["chunk_size"], "pytorch_compile_mode": None, **cfg["model"]})
    schedule = {"peak_lr": cfg["learning_rate"], **cfg.get("lr_schedule", {})}
    return replace(base, name="tacmind", exp_name="run", model=model,
                   data=DataFactory(stats, tuple(model.tactile_image_keys)), seed=cfg["seed"],
                   batch_size=cfg["batch_size"], num_workers=cfg["num_workers"],
                   num_train_steps=cfg["steps"], save_interval=cfg["save_freq"],
                   checkpoint_base_dir=str(Path(cfg["output_dir"]) / "checkpoints"),
                   assets_base_dir=str(Path(cfg["output_dir"]) / "assets"),
                   pytorch_weight_path=cfg.get("pretrained_path"),
                   lr_schedule=replace(base.lr_schedule, **schedule),
                   optimizer=replace(base.optimizer, **cfg.get("optimizer", {})),
                   wandb_enabled=False, overwrite=False, resume=False)


def compute_statistics(dataset):
    from n0vtla import transforms
    from n0vtla.shared.normalize import RunningStats

    delta = transforms.DeltaActions(transforms.make_bool_mask(7, -1))
    return joint_action_statistics(dataset, RunningStats, delta)


def train(cfg, manifest):
    from n0vtla.models_pytorch.n0vtla_policy import N0VTLAPolicy
    from scripts import train_pytorch

    dataset = EpisodeDataset(cfg["prepared_root"], cfg["chunk_size"], cameras(cfg["policy_type"]),
                             tactile_baselines=True)
    stats = compute_statistics(dataset)
    config = make_config(cfg, stats)
    train_pytorch.train_loop(
        config,
        dataset=dataset,
        checkpoint_callback=lambda path: bind_checkpoint(path, cfg, manifest),
        model_class=N0VTLAPolicy,
    )


class Inference:
    def __init__(self, cfg, checkpoint):
        from n0vtla.policies.policy_config import create_trained_policy
        from n0vtla.shared import normalize

        checkpoint = Path(checkpoint)
        weights = checkpoint / "model.safetensors"
        if not weights.is_file():
            raise FileNotFoundError(weights)
        stats = normalize.load(checkpoint / "assets" / "tacmind")
        config = make_config(cfg, stats)
        self.policy = create_trained_policy(config, checkpoint, norm_stats=stats, pytorch_device=cfg["device"])

    def infer(self, sample):
        return self.policy.infer(sample)["actions"]


def load(cfg, checkpoint):
    return Inference(cfg, checkpoint)

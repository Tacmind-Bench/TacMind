"""OpenPI native PyTorch trainer with a portable TacMind episode loader."""
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from policy.adapters import joint_action_statistics
from policy.checkpoint import bind_checkpoint
from policy.config import cameras
from policy.data import EpisodeDataset


@dataclass(frozen=True)
class Inputs:
    def __call__(self, sample):
        image = dict(base_0_rgb=sample["agentview"], left_wrist_0_rgb=sample["wristview"],
                     right_wrist_0_rgb=np.zeros_like(sample["agentview"]))
        mask = dict(base_0_rgb=np.True_, left_wrist_0_rgb=np.True_, right_wrist_0_rgb=np.False_)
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
    joint_action_mode: str = "relative"

    def create(self, assets_dirs, model_config):
        from openpi import transforms
        from openpi.training.config import DataConfig, ModelTransformFactory

        if self.joint_action_mode not in ("absolute", "relative"):
            raise ValueError("OpenPI joint_action_mode must be absolute or relative")
        data_transforms = transforms.Group(inputs=[Inputs()], outputs=[Outputs()])
        if self.joint_action_mode == "relative":
            # Native OpenPI anchors every target to the same observed joints.
            # Gripper commands remain absolute; inverse runs after unnormalization.
            mask = transforms.make_bool_mask(7, -1)
            data_transforms = data_transforms.push(
                inputs=[transforms.DeltaActions(mask)], outputs=[transforms.AbsoluteActions(mask)])
        return DataConfig(
            repo_id="tacmind", asset_id="tacmind", norm_stats=self.norm_stats,
            data_transforms=data_transforms,
            model_transforms=ModelTransformFactory()(model_config),
            use_quantile_norm=model_config.pi05,
        )


def make_config(cfg, stats):
    from openpi.training.config import get_config

    base = get_config("pi05_libero")
    model = replace(base.model, **{"action_horizon": cfg["chunk_size"], "pytorch_compile_mode": None, **cfg["model"]})
    return replace(base, name="tacmind", exp_name="run", model=model,
                   data=DataFactory(stats, cfg.get("joint_action_mode", "relative")), seed=cfg["seed"],
                   batch_size=cfg["batch_size"], num_workers=cfg["num_workers"],
                   num_train_steps=cfg["steps"], save_interval=cfg["save_freq"],
                   checkpoint_base_dir=str(Path(cfg["output_dir"]) / "checkpoints"),
                   assets_base_dir=str(Path(cfg["output_dir"]) / "assets"),
                   pytorch_weight_path=cfg.get("pretrained_path"),
                   lr_schedule=replace(base.lr_schedule, peak_lr=cfg["learning_rate"]),
                   wandb_enabled=False, overwrite=False, resume=False)


def compute_statistics(dataset, joint_action_mode="relative"):
    from openpi import transforms
    from openpi.shared.normalize import RunningStats

    if joint_action_mode not in ("absolute", "relative"):
        raise ValueError("OpenPI joint_action_mode must be absolute or relative")
    delta = transforms.DeltaActions(transforms.make_bool_mask(7, -1) if joint_action_mode == "relative" else None)
    return joint_action_statistics(dataset, RunningStats, delta)


def train(cfg, manifest):
    from scripts import train_pytorch

    dataset = EpisodeDataset(cfg["prepared_root"], cfg["chunk_size"], cameras(cfg["policy_type"]))
    stats = compute_statistics(dataset, cfg["joint_action_mode"])
    config = make_config(cfg, stats)
    train_pytorch.train_loop(
        config,
        dataset=dataset,
        checkpoint_callback=lambda path: bind_checkpoint(path, cfg, manifest),
    )


class Inference:
    def __init__(self, cfg, checkpoint):
        from openpi.policies.policy_config import create_trained_policy
        from openpi.shared import normalize

        stats = normalize.load(Path(checkpoint) / "assets" / "tacmind")
        self.policy = create_trained_policy(make_config(cfg, stats), checkpoint,
                                            norm_stats=stats, pytorch_device=cfg["device"])
        self.native_frs = False

    def enable_frs(self):
        if not self.policy._is_pytorch_model:
            raise ValueError("OpenPi FRS requires the native PyTorch runtime")
        from functools import partial
        from policy.openpi_frs import sample_actions
        self.policy._sample_actions = partial(sample_actions, self.policy._model)
        self.native_frs = True

    def infer(self, sample):
        return self.policy.infer(sample)["actions"]


def load(cfg, checkpoint):
    return Inference(cfg, checkpoint)

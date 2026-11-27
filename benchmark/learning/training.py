"""Configure datasets and delegate training to official LeRobot."""

from contextlib import ExitStack
import json
from dataclasses import dataclass, replace
from pathlib import Path

from lerobot.configs.train import TrainPipelineConfig


@dataclass
class EMAConfig:
    decay: float = 0.9999
    inv_gamma: float = 1.0
    power: float = 0.75


@dataclass
class TacMindTrainPipelineConfig(TrainPipelineConfig):
    """Use the official checkpoint writer to persist the data actually trained on."""
    training_provenance: dict | None = None
    ema: EMAConfig | None = None

    def validate(self):
        super().validate()
        _prepare_training(self)
        if self.policy.type == "diffusion" and self.ema is None:
            self.ema = EMAConfig()


def _prepare_training(cfg):
    """Resolve dataset paths and model inputs after CLI/resume overrides."""
    from benchmark.learning.config import ROOT, policy_input_features
    from benchmark.learning.provenance import training_provenance
    from policy.config import require_full_training_dataset

    require_full_training_dataset(cfg.dataset.episodes)
    root = Path(cfg.dataset.root).expanduser()
    root = (ROOT / root).resolve()
    cfg.dataset.root = str(root)
    info = json.loads((root / "meta/info.json").read_text())
    provenance = training_provenance(root)
    if len(provenance["dataset"]["episodes"]) != info["total_episodes"]:
        raise ValueError(f"Conversion metadata must cover every episode in {root}")
    if cfg.resume and cfg.training_provenance != provenance:
        raise ValueError("Optimizer resume requires the same complete training dataset")
    cfg.training_provenance = provenance
    cfg.policy.input_features = policy_input_features(info["features"])
    if cfg.policy.type == "diffusion":
        shortest = min(row["frames"] for row in provenance["dataset"]["metadata"]["episodes"])
        if not 0 <= cfg.policy.drop_n_last_frames < shortest:
            raise ValueError(f"Diffusion Policy drop_n_last_frames must be in [0, {shortest}) for this dataset")
        if images := cfg.policy.image_features:
            # DP stacks both camera tensors before encoding them.
            shape = next(iter(images.values())).shape
            cfg.policy.input_features.update({key: replace(feature, shape=shape) for key, feature in images.items()})


def _training_dataset(cfg):
    from lerobot.datasets.factory import make_dataset

    dataset = make_dataset(cfg)
    if cfg.policy.type == "diffusion":
        images = cfg.policy.image_features
        if any(tuple(dataset.meta.features[key]["shape"][:2]) != tuple(feature.shape[-2:])
               for key, feature in images.items()):
            from torchvision.transforms.v2 import Compose, Resize

            resize = Resize(next(iter(images.values())).shape[-2:], antialias=True)
            augment = dataset.image_transforms
            dataset.image_transforms = Compose([resize, augment]) if augment is not None else resize
    return dataset


def train(cfg: TacMindTrainPipelineConfig):
    """Use the official loop, optimizer, processors and checkpoint implementation."""
    from lerobot.scripts import lerobot_train
    from policy.adapters import temporary_attribute

    # LeRobot's CLI decorator accepts only an exact TrainPipelineConfig type;
    # our subclass is already parsed and must reach its unchanged training loop.
    trainer = lerobot_train.train.__wrapped__
    original_make_policy = lerobot_train.make_policy
    with ExitStack() as overrides:
        def make_policy(*args, **kwargs):
            model = original_make_policy(*args, **kwargs)
            if model.config.type == "diffusion":
                from policy.diffusion.ema import training_ema

                overrides.enter_context(training_ema(lerobot_train, cfg, model))
            return model

        overrides.enter_context(temporary_attribute(lerobot_train, "make_dataset", _training_dataset))
        overrides.enter_context(temporary_attribute(lerobot_train, "make_policy", make_policy))
        return trainer(cfg)


def main():
    import lerobot.policies  # noqa: F401  # Register the native policy configuration types.
    from lerobot.configs import parser

    @parser.wrap()
    def dispatch(cfg: TacMindTrainPipelineConfig):
        return train(cfg)

    dispatch()


if __name__ == "__main__":
    main()

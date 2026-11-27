"""Training and serving lifecycle; concrete policies supply their data config."""

import os
import pathlib
import sys
from dataclasses import dataclass, field
from enum import Enum
from typing import Literal

import torch
from accelerate.state import PartialState
from loguru import logger
from torch import distributed as dist
from transformers import AutoProcessor
from transformers.trainer_utils import get_last_checkpoint

from tacmind0.constants.robot import ActionMode
from tacmind0.runtime.trainer import PolicyTrainer, safe_save_model_for_hf_trainer

from .model import BaseModelConfig
from .optimization import OptimizerConfig
from .serving import BaseInferenceConfig
from .training import BaseTrainerConfig


@dataclass
class BaseExperiment:
    task: Literal["train", "inference"] = "train"
    model_config: BaseModelConfig = field(default_factory=BaseModelConfig)
    optimizer_config: OptimizerConfig = field(default_factory=OptimizerConfig)
    trainer_config: BaseTrainerConfig = field(default_factory=BaseTrainerConfig)
    inference_config: BaseInferenceConfig = field(default_factory=BaseInferenceConfig)
    logger_level: str = "INFO"

    def __post_init__(self):
        logger.remove()
        logger.add(sys.stdout, level=self.logger_level)

    def _ensure_norm_stats(self, num_workers: int) -> None:
        horizon = self.model_config.chunk_size
        path = self.data_config.norm_stats_path(horizon)
        initialized = dist.is_initialized()
        distributed = initialized or int(os.environ.get("WORLD_SIZE", "1")) > 1
        if distributed and not initialized:
            PartialState(cpu=not torch.cuda.is_available())

        error = None
        if not distributed or dist.get_rank() == 0:
            try:
                if path.is_file():
                    logger.info(f"Using norm stats from {path}")
                else:
                    self.data_config.compute_norm_stats(horizon, num_workers=num_workers)
            except Exception as exc:
                error = exc

        status = [None if error is None else f"{type(error).__name__}: {error}"]
        if distributed:
            dist.broadcast_object_list(status, src=0)
        if error is not None:
            raise error
        if status[0] is not None:
            raise RuntimeError(f"Normalization failed on rank 0: {status[0]}")
        if not path.is_file():
            raise FileNotFoundError(f"Normalization statistics are missing: {path}")

    def _initialize_train(self, *, resume_from_checkpoint, normalization_workers):
        self.local_rank = int(os.environ.get("LOCAL_RANK", 0))

        logger.info(f"Local rank: {self.local_rank}")
        if self.local_rank != 0:
            logger.remove()
            logger.add(lambda msg: None)

        self._ensure_norm_stats(normalization_workers)

        model = self.model_config.build_model()
        self.model = model
        self.optimizer_config.prepare_model(model)
        model.config.use_cache = False
        model.model.vlm.config.use_cache = False

        processor = AutoProcessor.from_pretrained(
            self.model_config.model_name_or_path,
            config=model.config,
            trust_remote_code=True,
        )
        self.processor = processor
        self.tokenizer = processor.tokenizer

        train_dataset, data_collator = self.data_config.build_dataset(
            processor=processor,
            action_horizon=self.model_config.chunk_size,
            tokenizer_max_length=self.trainer_config.model_max_length,
            pad_to_multiple_of=self.trainer_config.pad_to_multiple_of,
        )

        trainer_kwargs = {
            "model": self.model,
            "processing_class": self.processor,
            "exp_config": self,
            "train_dataset": train_dataset,
            "data_collator": data_collator,
        }
        trainer = PolicyTrainer(**trainer_kwargs)
        self.trainer = trainer

    def train(self, *, callbacks=(), resume_from_checkpoint=True, normalization_workers=32):
        if isinstance(resume_from_checkpoint, bool):
            output = pathlib.Path(self.trainer_config.output_dir)
            resume_from_checkpoint = (
                get_last_checkpoint(str(output))
                if resume_from_checkpoint and output.is_dir()
                else None
            )
        self._initialize_train(
            resume_from_checkpoint=resume_from_checkpoint,
            normalization_workers=normalization_workers,
        )
        for callback in callbacks:
            self.trainer.add_callback(callback)

        self.trainer.train(resume_from_checkpoint=resume_from_checkpoint)

        self.trainer.save_state()
        self.model.config.use_cache = True
        self.model.model.vlm.config.use_cache = True
        safe_save_model_for_hf_trainer(
            trainer=self.trainer,
            output_dir=self.trainer_config.output_dir,
        )
        logger.info(
            f"Training completed and model saved to {self.trainer_config.output_dir}"
        )

    def _initialize_inference_runtime(self) -> None:
        """Build the model and transforms shared by inference entry points."""
        checkpoint = pathlib.Path(self.model_config.model_name_or_path)
        norm_stats_path = checkpoint / "norm_stats.json"
        if not norm_stats_path.is_file():
            raise FileNotFoundError(f"TacMind-0 inference requires checkpoint statistics at {norm_stats_path}")
        logger.info(f"Loading model and normalization stats from {checkpoint}")
        model = self.model_config.build_model()
        metadata = self.data_config.dataset_metadata()
        default_robot_type = metadata.get("robot_type")
        if isinstance(default_robot_type, Enum):
            default_robot_type = default_robot_type.value
        self.inference_config.default_robot_type = default_robot_type
        self.inference_config.default_state_desc = metadata.get("state_desc")
        self.inference_config._initialize(
            model=model,
            model_name_or_path=self.model_config.model_name_or_path,
            norm_stats_path=str(norm_stats_path),
            n_bins=self.data_config.n_bins,
            model_max_length=self.trainer_config.model_max_length,
            use_absolute_action=(self.data_config.action_mode == ActionMode.RELATIVE),
            add_state=self.data_config.add_state,
        )

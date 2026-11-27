"""Explicit target JSONL conversion and native OpenDM relative-action training."""
import os
from pathlib import Path
import shutil

from policy.adapters import on_main_process
from policy.checkpoint import bind_checkpoint
from policy.data import export_episode_jsonl, native_state


def export_jsonl(cfg, manifest):
    destination = Path(cfg["output_dir"]) / "opendm_data"
    return export_episode_jsonl(cfg["prepared_root"], destination, manifest["episodes"])


def experiment(cfg, checkpoint=None):
    from opendm.constants.robot import RobotStateDesc
    from opendm.dataset.register import register_dataset
    from opendm.exp.dm05_exp import DM05Exp
    desc = [RobotStateDesc.JOINT] * 7 + [RobotStateDesc.GRIPPER]
    register_dataset({"tacmind": dict(jsonl_dir=str(Path(cfg["output_dir"]) / "opendm_data"),
                                    image_dir=cfg["prepared_root"], image_keys=["images_1", "images_2"],
                                    image_prompts=["Agent view", "Wrist view"], state_desc=desc,
                                    robot_type="TacMind Panda")})
    exp = DM05Exp()
    exp.model_config.model_name_or_path = str(checkpoint or cfg["pretrained_path"])
    exp.model_config.chunk_size = cfg["chunk_size"]
    exp.use_lora = cfg["model"].get("use_lora", False)
    for key, value in cfg["model"].items():
        if key == "use_lora":
            continue
        if not hasattr(exp.model_config, key):
            raise ValueError(f"Unknown OpenDM model setting: {key}")
        setattr(exp.model_config, key, value)
    exp.data_config.dataset_name = "tacmind"
    exp.data_config.norm_stats_root = str(Path(cfg["output_dir"]) / "normalization")
    exp.inference_config.output_action_dim = 8
    exp.inference_config.image_prompts = ["Agent view", "Wrist view"]
    exp.inference_config.backend = "default"
    exp.optimizer_config.base_lr = cfg["learning_rate"]
    exp.trainer_config.output_dir = str(Path(cfg["output_dir"]) / "checkpoints")
    exp.trainer_config.num_train_steps = cfg["steps"]
    exp.trainer_config.seed = cfg["seed"]
    exp.trainer_config.run_name = Path(cfg["output_dir"]).name
    exp.trainer_config.per_device_train_batch_size = cfg["batch_size"]
    exp.trainer_config.save_steps = cfg["save_freq"]
    exp.trainer_config.dataloader_num_workers = cfg["num_workers"]
    exp.trainer_config.dataloader_persistent_workers = cfg["num_workers"] > 0
    exp.trainer_config.dataloader_prefetch_factor = 2 if cfg["num_workers"] else None
    exp.trainer_config.fsdp1 = False
    exp.trainer_config.gradient_accumulation_steps = 1
    exp.trainer_config.logging_steps = 10
    return exp


def train(cfg, manifest):
    from transformers import TrainerCallback, set_seed
    set_seed(cfg["seed"])
    os.environ.setdefault("WORLD_SIZE", "1")
    on_main_process(lambda: export_jsonl(cfg, manifest))
    exp = experiment(cfg)
    exp.data_config.jsonl_cache_bytes = 64 * 1024 * 1024

    def bind(path):
        shutil.copy2(exp.data_config.norm_stats_path(cfg["chunk_size"]), path / "norm_stats.json")
        exp.processor.save_pretrained(path)
        bind_checkpoint(path, cfg, manifest)

    class BindingCallback(TrainerCallback):
        def on_save(self, args, state, control, **kwargs):
            if state.is_world_process_zero:
                bind(Path(args.output_dir) / f"checkpoint-{state.global_step}")

    exp.train(callbacks=(BindingCallback(),), normalization_workers=cfg["num_workers"])
    on_main_process(lambda: bind(Path(exp.trainer_config.output_dir)))


class Inference:
    def __init__(self, cfg, checkpoint):
        import torch

        self.exp = experiment(cfg, checkpoint)
        device = torch.device(cfg["device"])
        previous_rank = os.environ.get("LOCAL_RANK")
        try:
            # The native initializer selects its CUDA device from LOCAL_RANK.
            if device.type == "cuda":
                torch.cuda.set_device(device)
                device = torch.device("cuda", torch.cuda.current_device())
                os.environ["LOCAL_RANK"] = str(device.index)
            self.exp._initialize_inference_runtime()
        finally:
            if previous_rank is None:
                os.environ.pop("LOCAL_RANK", None)
            else:
                os.environ["LOCAL_RANK"] = previous_rank
        if torch.device(self.exp.inference_config.device) != device:
            raise RuntimeError(f"OpenDM requested {device}, initialized {self.exp.inference_config.device}")

    def infer(self, sample):
        from PIL import Image
        from opendm.constants.robot import RobotStateDesc
        data = dict(images=[Image.fromarray(sample[view]) for view in ("agentview", "wristview")],
                    history_images=[], prompt=sample["prompt"], state=native_state(sample["state"]),
                    meta_data=dict(robot_type="TacMind Panda", speed="0.5", control_mode=None,
                                   state_desc=[RobotStateDesc.JOINT] * 7 + [RobotStateDesc.GRIPPER]))
        return self.exp.inference_config._predict(data)


def load(cfg, checkpoint):
    return Inference(cfg, checkpoint)

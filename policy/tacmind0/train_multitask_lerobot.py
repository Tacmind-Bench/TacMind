"""Train TacMind-0 from a multitask LeRobot dataset and pretrained Tac-LeWM."""
import argparse
import json
import os
from pathlib import Path
import shutil
import time


POLICY_STEPS = 100_000
SAVE_STEPS = 10_000


def training_batch_sizes(cfg, *, world_size=None):
    """Keep the effective global batch exactly 32 on every supported GPU count."""
    world_size = int(os.environ.get('WORLD_SIZE', '1')) if world_size is None else world_size
    if type(world_size) is not int or world_size <= 0 or 32 % world_size:
        raise ValueError('WORLD_SIZE must be one of 1, 2, 4, 8, 16, 32 to keep global batch 32')
    batch = cfg.get('per_device_batch_size', min(8, 32 // world_size))
    if type(batch) is not int or batch <= 0 or 32 % (world_size * batch):
        raise ValueError(
            f'per_device_batch_size must be a positive integer and WORLD_SIZE × '
            f'per_device_batch_size must divide global batch 32 exactly; '
            f'got WORLD_SIZE={world_size}, per_device_batch_size={batch!r}'
        )
    return batch, 32 // (world_size * batch)


def bind_checkpoint(path, *, norm_file, processor):
    """Keep the trained policy's normalization and processor with its weights."""
    path = Path(path)
    from policy.tacmind0.representation import write_contract

    shutil.copy2(norm_file, path / 'norm_stats.json')
    processor.save_pretrained(path)
    write_contract(path)


def prepare(cfg):
    from benchmark.io import staged_directory
    from policy.tacmind0.lerobot_input import export_index
    from policy.tacmind0.representation import write_contract

    output = Path(cfg['output'])
    if output.is_dir():
        output = output.resolve()
    with staged_directory(output, allow_empty=True) as staged:
        index = staged / 'episodes'
        count = export_index(cfg['dataset'], index)
        write_contract(staged)
        episodes = sum(1 for _ in index.glob('*.jsonl'))
    print(f'Prepared {episodes} LeRobot episodes and {count} frames', flush=True)


def cache_tactile(cfg):
    from policy.tacmind0.representation import require_weights
    from policy.tacmind0.tactile_cache import build_tactile_cache

    output = Path(cfg['output'])
    episodes = output / 'episodes'
    if not episodes.is_dir():
        raise FileNotFoundError(
            f'Prepared LeRobot episode indices are missing: {episodes}'
        )
    require_weights(output)
    count = build_tactile_cache(cfg['dataset'], output / 'tactile_cache')
    print(f'Cached {count} prepared tactile frame pairs', flush=True)


def train(cfg):
    if cfg.get('action_encoding') is not None:
        raise ValueError('TacMind-0 direct training requires the native action encoding')
    world_size = int(os.environ.get('WORLD_SIZE', '1'))
    batch, accumulation = training_batch_sizes(cfg, world_size=world_size)
    from policy.tacmind0.representation import (
        require_dataset,
        require_training_checkpoints,
        require_weights,
    )

    lineage = require_dataset(cfg['dataset'], require_lineage=True)
    output = Path(cfg['output'])
    episodes = output / 'episodes'
    expected = {f'episode_{index:06d}.jsonl' for index in range(len(lineage['episodes']))}
    if not expected or {path.relative_to(episodes).as_posix() for path in episodes.rglob('*.jsonl')} != expected:
        raise ValueError(f'TacMind-0 needs a complete episode index at {episodes}. Prepare the dataset again.')
    require_weights(output)
    checkpoint = require_training_checkpoints(cfg['base'], output / 'policy')
    if checkpoint is None:
        require_weights(cfg['world_weights'])
        require_weights(cfg['world_resources'])

    from transformers import TrainerCallback, set_seed
    from tacmind0.policy.experiment import TacMind0Experiment
    from policy.tacmind0.lerobot_input import make_image_transforms
    from policy.tacmind0.experiment import apply_recipe

    global_batch = world_size * batch * accumulation
    set_seed(cfg.get('seed', 19))
    exp = TacMind0Experiment()
    apply_recipe(exp, cfg.get('recipe'))
    exp.model_config.model_name_or_path = cfg['base']
    exp.model_config.chunk_size = 32
    exp.model_config.tactile_weights = cfg['world_weights']
    exp.model_config.backbone_config = str(Path(cfg['world_resources']) / 'backbone_config.json')
    exp.model_config.replace_tactile_encoder = False
    exp.data_config.jsonl_dir = str(episodes)
    exp.data_config.image_dir = cfg['dataset']
    exp.data_config.norm_file = str(output / 'norm_stats.json')
    tactile_cache = output / 'tactile_cache'
    exp.data_config.image_transforms = make_image_transforms(
        cfg['dataset'],
        exp.data_config.marker_cache_size,
        lineage=lineage,
        tactile_cache=tactile_cache if tactile_cache.exists() else None,
    )
    trainer = exp.trainer_config
    trainer.output_dir = str(output / 'policy')
    trainer.num_train_steps = cfg.get('steps', POLICY_STEPS)
    trainer.per_device_train_batch_size = batch
    trainer.gradient_accumulation_steps = accumulation
    trainer.save_steps = cfg.get('save_steps', SAVE_STEPS)
    trainer.logging_steps = cfg.get('logging_steps', 10)
    trainer.seed = cfg.get('seed', 19)
    trainer.fsdp1 = False
    exp.optimizer_config.base_lr = 2.5e-5

    def bind(path):
        bind_checkpoint(path, norm_file=exp.data_config.norm_file,
                        processor=exp.processor)

    class BindingCallback(TrainerCallback):
        def on_train_begin(self, args, state, control, **kwargs):
            # TrainerState from the old run also contains the old save interval.
            state.save_steps = args.save_steps
            state.logging_steps = args.logging_steps
            self.last_step = state.global_step
            self.last_time = time.monotonic()
            if state.is_world_process_zero:
                print(f'Training schedule: {state.global_step} -> {args.max_steps}; '
                      f'save every {args.save_steps}; global batch {global_batch}; '
                      f'per GPU {args.per_device_train_batch_size}; '
                      f'accumulation {args.gradient_accumulation_steps}', flush=True)

        def on_log(self, args, state, control, logs=None, **kwargs):
            now = time.monotonic()
            if state.is_world_process_zero and state.global_step > self.last_step:
                seconds = (now - self.last_time) / (state.global_step - self.last_step)
                record = dict(step=state.global_step, max_steps=args.max_steps,
                              seconds_per_step=seconds, samples_per_second=global_batch / seconds,
                              unix_time=time.time(), metrics=logs)
                with (output / 'progress.jsonl').open('a') as stream:
                    stream.write(json.dumps(record) + '\n')
            self.last_step, self.last_time = state.global_step, now

        def on_save(self, args, state, control, **kwargs):
            if state.is_world_process_zero:
                bind(Path(args.output_dir) / f'checkpoint-{state.global_step}')

    exp.train(callbacks=(BindingCallback(),), resume_from_checkpoint=checkpoint)
    if exp.trainer.is_world_process_zero():
        bind(Path(trainer.output_dir))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('stage', choices=('prepare', 'cache-tactile', 'train'),
                        help='prepare episode indices, optionally cache tactile frames, or train')
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    if args.stage == 'prepare':
        prepare(cfg)
    elif args.stage == 'cache-tactile':
        cache_tactile(cfg)
    else:
        train(cfg)


if __name__ == '__main__':
    main()

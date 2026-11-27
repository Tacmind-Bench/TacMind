# Policy training

[Benchmark guide](../README.md) · [简体中文](training.zh-CN.md)

Run commands from the repository root in the [learning terminal](../README.md#learning-terminal). The single-task examples use the [converted Precision 0 dataset](../README.md#dataset-conversion). Use the [evaluation guide](../README.md#policy-evaluation) with an existing checkpoint.

## TacMind-0

Inputs must include `agentview` and `wristview` RGB, joint states, language instructions and
`observation.images.deformation_left/right`, the lossless FOTS displacement-arrow images.
Keep the generated `tactile_input.json` with each training bundle.

<a id="tacmind0-setup"></a>
### 1. Prepare the environment and pretrained weights

Prepare the Python 3.12 training environment in a fresh terminal without Isaac. If `tacmind0-python` already exists, start with the second command.

```bash
conda create -n tacmind0-python python=3.12 pip
conda run -n tacmind0-python python -m venv policy/TacMind-0/.venv
policy/TacMind-0/.venv/bin/python -m pip install -r policy/TacMind-0/requirements.txt
policy/TacMind-0/.venv/bin/python -m pip install --no-deps -e policy/TacMind-0
```

Download OpenDM 0.5 with its configuration and processor or tokenizer files. Download the DINO weights only when pretraining Tac-LeWM.

| Resource | Source and local location | Use |
| --- | --- | --- |
| OpenDM 0.5 | [Dexmal/DM05](https://huggingface.co/Dexmal/DM05) → `data/weights/DM05/` | `pretrained_path` |
| DINOv2 Small | [facebook/dinov2-with-registers-small](https://huggingface.co/facebook/dinov2-with-registers-small) → `data/weights/dinov2-with-registers-small/` | Tac-LeWM `backbone_dir` |
| DINOv3 ViT-B/16 | [facebook/dinov3-vitb16-pretrain-lvd1689m](https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m) → `data/weights/dinov3-vitb16/` | Tac-LeWM `vision_backbone_dir` |

Request access to DINOv3 before pretraining. If you already have Tac-LeWM weights pretrained on Deformation images and matching `resources/`, proceed to step 3.

<a id="taclewm-pretraining"></a>
### 2. Train Tac-LeWM

Use a GSmini multitask LeRobot dataset with vision, FOTS Deformation images and absolute joint actions.
To build one from HDF5 recordings, copy the [collection index](../examples/learning/collections.json) and set its paths to the manifests you want to convert. Relative paths resolve from the copied index's directory, so update the template paths after copying it to `tmp/`.

```bash
mkdir -p tmp
cp examples/learning/collections.json tmp/collections.json
```

```bash
python -m benchmark.learning.gsmini_multitask_lerobot \
  --source-index tmp/collections.json \
  --episodes-per-task 100 \
  --output data/lerobot/gsmini_multitask --repo-id tacmind/gsmini_multitask
```

Tac-LeWM pretraining uses all 100 demonstrations per task. Tac-LeWM fine-tuning, TacMind-0 policy training and Tac-FRS use every episode in the dataset supplied to each stage.

Install the pretraining environment and copy the configuration template.

```bash
conda run -n tacmind0-python python -m venv policy/TacMind-0/.venv-pretraining
policy/TacMind-0/.venv-pretraining/bin/python -m pip install -r policy/TacMind-0/requirements-pretraining.txt
mkdir -p tmp
cp policy/configs/taclewm_pretrain.json tmp/pretrain.json
```

Update the fields below in `tmp/pretrain.json` and set `dataset_path` to your multitask dataset. Keep the remaining recipe parameters from the template.

```json
{
  "runtime_python": "policy/TacMind-0/.venv-pretraining/bin/python",
  "dataset_path": "/path/to/gsmini_multitask_lerobot",
  "output_dir": "data/runs/taclewm_pretrain",
  "backbone_dir": "data/weights/dinov2-with-registers-small",
  "vision_backbone_dir": "data/weights/dinov3-vitb16",
  "devices": 3
}
```

Match `devices` to the GPU count selected by `CUDA_VISIBLE_DEVICES` and choose a new `output_dir` for each run.

```bash
CUDA_VISIBLE_DEVICES=0,1,2 python -m policy.taclewm --config tmp/pretrain.json
```

Keep `checkpoints/weights_epoch_N.pt`, its adjacent `tactile_input.json`, and the complete `resources/` directory for TacMind-0 training. The default checkpoint is `weights_epoch_20.pt`. This entry does not support optimizer resume.

<a id="tacmind0-policy-training"></a>
### 3. Train the target-task policy and Tac-FRS

```bash
mkdir -p tmp
cp policy/configs/tacmind0.json tmp/tacmind0_precision0.json
```

Update the template paths below if your data or weights are in a different location.

| Field | Precision 0 example |
| --- | --- |
| `dataset.root` / `dataset.repo_id` | `data/lerobot/gsmini_precision0` / `tacmind/gsmini_precision0` |
| `runtime_python` | `policy/TacMind-0/.venv/bin/python` |
| `pretrained_path` | `data/weights/DM05` |
| `model.world_weights` | `data/runs/taclewm_pretrain/checkpoints/weights_epoch_20.pt` |
| `model.resources` | `data/runs/taclewm_pretrain/resources` |
| `output_dir` | `data/runs/precision0_tacmind0` (new directory) |

```bash
CUDA_VISIBLE_DEVICES=0 tacmind learning train --config tmp/tacmind0_precision0.json
```

The pipeline adapts Tac-LeWM, trains VTLA, then trains Tac-FRS. Find the completed checkpoints in `output_dir/stages.json` and use the policy or Tac-FRS checkpoint for [evaluation](../README.md#policy-evaluation).
The full pipeline runs in one process. Multi-GPU training is available when running only `model.stage=policy`. The unified entry does not support optimizer resume.

## Baseline policies

<a id="supported-policies"></a>
### Supported policies

| Policy | Configuration |
| --- | --- |
| ACT | [act/config.json](../policy/act/config.json) |
| Diffusion Policy | [diffusion/config.json](../policy/diffusion/config.json) |
| OpenPI (π0.5) | [configs/openpi.json](../policy/configs/openpi.json) |
| OpenDM (DM05) | [configs/opendm.json](../policy/configs/opendm.json) |
| N0-VTLA | [configs/n0-vtla.json](../policy/configs/n0-vtla.json) |
| ACT Tactile | [configs/act_tactile.json](../policy/configs/act_tactile.json) |

<a id="source-and-environment-setup"></a>

Use the [model environment table](../README.md#supported-policies) to prepare dependencies. ACT Tactile also needs ImageNet weights to initialize visual ResNet18.

<a id="training-configuration"></a>
### Training configuration

Set the fields below in a copy of the selected model configuration before launching training.

| Field | Value |
| --- | --- |
| `dataset.root` / `dataset.repo_id` | Dataset directory and identifier |
| `output_dir` | New training output directory |
| `runtime_python` | Python executable for models with a separate environment |
| `pretrained_path` | OpenPI/N0-VTLA PyTorch directory containing `model.safetensors` or the DM05 directory for OpenDM |

Resolve relative paths from the repository root.
Use a new directory under `data/runs/` for each run and keep its checkpoint files together for [evaluation](../README.md#policy-evaluation).
For benchmark runs, convert 100 successful demonstrations per task. Training and normalization use the full dataset.

#### Other model settings

ACT Tactile and N0-VTLA also require `gsmini_left` and `gsmini_right` tactile RGB.
ACT Tactile publishes the latest completed checkpoint at `checkpoints/last/`. Set `model.tactile_ckpt` to start from an existing tactile encoder.
Resuming distributed ACT Tactile training requires the same complete dataset. Use `pretrained_path` to initialize a new run from weights trained on an episode subset.

#### Reuse prepared data

Models that use native-format data prepare episodes under `dataset.root/policy_exports/<policy_type>` by default.
Set `prepared_root` to choose another directory or run `tacmind learning prepare --config tmp/policy.json` separately. Reuse requires the complete dataset and matching policy type and prompt. On another host, copy the whole prepared directory, set `prepared_root`, and omit `dataset` and `prompt` to use the saved settings.

<a id="baseline-training"></a>
### Start training and resume

This example starts with a copy of the DP configuration.

```bash
mkdir -p tmp
cp policy/diffusion/config.json tmp/policy.json
```

Set the dataset and output paths before launching training.

```bash
tacmind learning train --config tmp/policy.json
```

<a id="training-and-checkpoint-resume"></a>
Resuming ACT/DP requires the same complete dataset and a complete checkpoint, including `pretrained_model/` and `training_state/`. Substitute the actual output path if it differs from the default.

```bash
tacmind learning train \
  --config data/runs/gsmini_precision0_dp/checkpoints/last/pretrained_model/train_config.json \
  --resume
```

<a id="advanced"></a>
## Advanced TacMind-0 usage

<a id="individual-stages"></a>
### Individual training stages

Activate the training environment to use the stage commands shown below.

```bash
source policy/TacMind-0/.venv/bin/activate
```

| Stage | Native entry |
| --- | --- |
| Tac-LeWM fine-tuning | `python -m tacmind0.tactile.finetune --help` |
| TacMind-0 policy training | `python -m tacmind0 --task train --help` |
| Tac-FRS | `python -m tacmind0.tac_frs.training --help` |

For fine-tuning, pass pretrained weights with `--weights` and matching configurations with `--resources`. Optimizer resume requires the original complete episode set.
Policy training needs the base policy directory, fine-tuned `encoder.pt` and `backbone_config.json`,
episode JSONL files and images. Tac-FRS requires the complete fine-tuned world model, not just
its encoder.

### Policy service

Activate the [inference environment](../README.md#tacmind0-inference) and provide a trained policy or Tac-FRS bundle containing its `norm_stats.json`.

```bash
source policy/TacMind-0/.venv-inference/bin/activate
python -m tacmind0 --task inference \
  --model-config.model-name-or-path /path/to/policy_or_frs_bundle
```

The default port is `7897`. Use `--inference-config.port` to select another port.

```python
from tacmind0.policy.client import TacMind0Client

client = TacMind0Client("http://127.0.0.1:7897")
client.reset(lane=0)
# Supply both Deformation images every simulation step, with consecutive frame indices starting at 0.
client.observe(left_deformation, right_deformation, frame_index=0, lane=0)
actions = client.infer(agentview, wrist, state, prompt, lane=0)
```

Pass RGB `uint8` images and eight joint and gripper values in `state`. The service returns physical actions of shape `(H, 8)`. Call `observe()` on every step, including while executing an existing action chunk.
Use separate lanes for parallel environments. For Tac-FRS, use `tacmind0.tac_frs.client.TacFRSClient`,
call `reset()` at each episode start and `close(lane=0)` when finished using the lane.

<a id="multitask"></a>
### Multitask policy training

Provide a multitask dataset in the [pretraining format](#taclewm-pretraining) and pretrained Tac-LeWM and OpenDM 0.5 weights. Set their paths in the training configuration.

```json
{
  "dataset": "/path/to/lerobot",
  "world_weights": "/path/to/taclewm/checkpoints/weights_epoch_20.pt",
  "world_resources": "/path/to/taclewm/resources",
  "base": "/path/to/dm05",
  "output": "/path/to/new-output"
}
```

```bash
source policy/TacMind-0/.venv/bin/activate
python -m policy.tacmind0.train_multitask_lerobot --config /path/to/direct.json prepare
torchrun --standalone --nproc_per_node=4 -m policy.tacmind0.train_multitask_lerobot \
  --config /path/to/direct.json train
```

The default uses global batch 32 and 100,000 steps, saving to `output/policy/checkpoint-N`
every 10,000 steps. Supported process counts are 1, 2, 4, 8, 16 and 32.
`process count × per_device_batch_size` must divide 32 exactly.
After interruption, resume with `train` and the same config. To create a checkpoint for unified single-task evaluation, use [staged training](#tacmind0-policy-training).

Each DataLoader worker reuses prepared tactile frames. After `prepare`, you can
also build a disk cache. Training reads `tactile_cache` from the same output
directory when it exists. The cache takes about 10.3 KiB per tactile frame pair.

```bash
python -m policy.tacmind0.train_multitask_lerobot --config /path/to/direct.json cache-tactile
```

Set the following fields under `recipe.trainer_config` to enable aligned padding
and tune DDP.

```json
{
  "pad_to_multiple_of": 64,
  "ddp_bucket_cap_mb": 128,
  "ddp_gradient_as_bucket_view": true
}
```

Aligned padding rounds up from the longest sequence in each batch and respects
`model_max_length`. Use the same config section to adjust `dataloader_num_workers`
and `dataloader_prefetch_factor`.

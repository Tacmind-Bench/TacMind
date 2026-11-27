# 训练策略

[Benchmark 使用指南](../README.zh-CN.md) · [English](training.md)

在[训练终端](../README.zh-CN.md#learning-terminal)运行命令，路径相对于仓库根目录。单任务示例使用[转换后的 Precision 0 数据](../README.zh-CN.md#dataset-conversion)。使用已有 checkpoint 可以直接[评测](../README.zh-CN.md#policy-evaluation)。

## TacMind-0

输入需要 `agentview`、`wristview` 视觉图像、关节状态、语言指令，以及
`observation.images.deformation_left/right` 中无损保存的 FOTS 位移箭头图像。
保存训练 bundle 时须一并保留生成的 `tactile_input.json`。

<a id="tacmind0-setup"></a>
### 1. 准备环境与预训练权重

在未加载 Isaac 的新终端准备 Python 3.12 训练环境。已有 `tacmind0-python` 时从第二条命令开始。

```bash
conda create -n tacmind0-python python=3.12 pip
conda run -n tacmind0-python python -m venv policy/TacMind-0/.venv
policy/TacMind-0/.venv/bin/python -m pip install -r policy/TacMind-0/requirements.txt
policy/TacMind-0/.venv/bin/python -m pip install --no-deps -e policy/TacMind-0
```

下载 OpenDM 0.5 权重，并保留对应配置及 processor 和 tokenizer 文件。预训练 Tac-LeWM 时还需下载 DINO 权重。

| 资源 | 来源与保存位置 | 用途 |
| --- | --- | --- |
| OpenDM 0.5 | [Dexmal/DM05](https://huggingface.co/Dexmal/DM05) → `data/weights/DM05/` | `pretrained_path` |
| DINOv2 Small | [facebook/dinov2-with-registers-small](https://huggingface.co/facebook/dinov2-with-registers-small) → `data/weights/dinov2-with-registers-small/` | Tac-LeWM 的 `backbone_dir` |
| DINOv3 ViT-B/16 | [facebook/dinov3-vitb16-pretrain-lvd1689m](https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m) → `data/weights/dinov3-vitb16/` | Tac-LeWM 的 `vision_backbone_dir` |

开始预训练前需申请访问 DINOv3 权重。已有使用 Deformation 图像预训练的 Tac-LeWM 权重和配套 `resources/` 时，可直接进入第 3 步。

<a id="taclewm-pretraining"></a>
### 2. 训练 Tac-LeWM

需要含视觉、FOTS Deformation 图像和绝对关节动作的 GSmini 多任务 LeRobot 数据集。
可从 HDF5 录制构建。先复制[集合索引](../examples/learning/collections.json)，再将其中的路径改为需要转换的清单。相对路径以复制后的索引所在目录为准，因此复制到 `tmp/` 后需要更新模板路径。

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

Tac-LeWM 预训练使用每个任务的全部 100 条示范。Tac-LeWM 微调、TacMind-0 策略训练和 Tac-FRS 同样使用各阶段数据集中的全部 episode。

安装预训练环境并复制配置模板。

```bash
conda run -n tacmind0-python python -m venv policy/TacMind-0/.venv-pretraining
policy/TacMind-0/.venv-pretraining/bin/python -m pip install -r policy/TacMind-0/requirements-pretraining.txt
mkdir -p tmp
cp policy/configs/taclewm_pretrain.json tmp/pretrain.json
```

参照下方示例更新 `tmp/pretrain.json`，将 `dataset_path` 指向实际的多任务数据集目录。其余训练参数沿用模板。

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

`devices` 应与 `CUDA_VISIBLE_DEVICES` 选定的 GPU 数量一致。每次训练选择新的 `output_dir`。

```bash
CUDA_VISIBLE_DEVICES=0,1,2 python -m policy.taclewm --config tmp/pretrain.json
```

保留 `checkpoints/weights_epoch_N.pt`、同目录的 `tactile_input.json` 和完整的 `resources/` 目录，供 TacMind-0 训练使用。默认权重为 `weights_epoch_20.pt`。此入口不支持优化器断点恢复。

<a id="tacmind0-policy-training"></a>
### 3. 训练目标任务策略与 Tac-FRS

```bash
mkdir -p tmp
cp policy/configs/tacmind0.json tmp/tacmind0_precision0.json
```

数据或权重位置不同时，在副本中更新下表所列路径。

| 字段 | Precision 0 示例 |
| --- | --- |
| `dataset.root` / `dataset.repo_id` | `data/lerobot/gsmini_precision0` / `tacmind/gsmini_precision0` |
| `runtime_python` | `policy/TacMind-0/.venv/bin/python` |
| `pretrained_path` | `data/weights/DM05` |
| `model.world_weights` | `data/runs/taclewm_pretrain/checkpoints/weights_epoch_20.pt` |
| `model.resources` | `data/runs/taclewm_pretrain/resources` |
| `output_dir` | `data/runs/precision0_tacmind0`（新目录） |

```bash
CUDA_VISIBLE_DEVICES=0 tacmind learning train --config tmp/tacmind0_precision0.json
```

流程依次适配 Tac-LeWM、训练 VTLA 和 Tac-FRS。`output_dir/stages.json` 记录已完成的 checkpoint 路径，可用 Policy 或 Tac-FRS checkpoint [评测](../README.zh-CN.md#policy-evaluation)。
完整流程使用单进程。单独运行 `model.stage=policy` 时可使用多 GPU。统一训练入口不支持优化器断点恢复。

## 其他策略

<a id="supported-policies"></a>
### 支持的模型

| 模型 | 配置 |
| --- | --- |
| ACT | [act/config.json](../policy/act/config.json) |
| Diffusion Policy | [diffusion/config.json](../policy/diffusion/config.json) |
| OpenPI（π0.5） | [configs/openpi.json](../policy/configs/openpi.json) |
| OpenDM（DM05） | [configs/opendm.json](../policy/configs/opendm.json) |
| N0-VTLA | [configs/n0-vtla.json](../policy/configs/n0-vtla.json) |
| ACT Tactile | [configs/act_tactile.json](../policy/configs/act_tactile.json) |

<a id="source-and-environment-setup"></a>

按[模型环境表](../README.zh-CN.md#supported-policies)准备依赖。ACT Tactile 首次初始化视觉 ResNet18 时还需要 ImageNet 权重。

<a id="training-configuration"></a>
### 训练配置

在所选模型配置的副本中填写下表字段，再启动训练。

| 字段 | 内容 |
| --- | --- |
| `dataset.root` / `dataset.repo_id` | 数据集目录与标识 |
| `output_dir` | 新的训练输出目录 |
| `runtime_python` | 使用独立环境的模型所需的 Python 可执行文件 |
| `pretrained_path` | OpenPI/N0-VTLA 的 PyTorch 权重目录（含 `model.safetensors`），或 OpenDM 使用的 DM05 目录 |

替换配置中的占位路径，相对路径以仓库根目录为基准。
每次训练在 `data/runs/` 下使用新目录，并完整保留 checkpoint 文件供[评测](../README.zh-CN.md#policy-evaluation)使用。
Benchmark 训练为每个任务转换 100 条成功示范。训练和归一化都使用完整数据集。

#### 其他模型设置

ACT Tactile 和 N0-VTLA 还需 `gsmini_left`、`gsmini_right` 触觉 RGB。
ACT Tactile 的 `checkpoints/last/` 指向最近保存完成的 checkpoint。用已有触觉编码器初始化模型时，填写 `model.tactile_ckpt`。
ACT Tactile 分布式续训需使用同一套完整数据。从旧子集训练的权重开始新跑次时，使用 `pretrained_path` 初始化。

#### 复用准备好的数据

使用原生数据格式的模型默认将数据准备到 `dataset.root/policy_exports/<policy_type>`。
可用 `prepared_root` 指定目录，或运行 `tacmind learning prepare --config tmp/policy.json` 单独准备。复用时须包含完整数据集，并与模型类型和 prompt 一致。跨机器复用时，复制整个准备目录，填写 `prepared_root` 并省略 `dataset` 和 `prompt`。

<a id="baseline-training"></a>
### 启动训练与断点恢复

以下示例使用 DP 配置的副本。

```bash
mkdir -p tmp
cp policy/diffusion/config.json tmp/policy.json
```

启动训练前，按上表填写数据集和输出路径。

```bash
tacmind learning train --config tmp/policy.json
```

<a id="training-and-checkpoint-resume"></a>
恢复 ACT/DP 训练需要使用同一套完整数据和完整 checkpoint，包括 `pretrained_model/` 和 `training_state/`。输出目录与默认值不同时，请替换示例路径。

```bash
tacmind learning train \
  --config data/runs/gsmini_precision0_dp/checkpoints/last/pretrained_model/train_config.json \
  --resume
```

<a id="advanced"></a>
## TacMind-0 进阶用法

<a id="individual-stages"></a>
### 独立训练阶段

启用训练环境后，用下表的命令查看各阶段参数。

```bash
source policy/TacMind-0/.venv/bin/activate
```

| 阶段 | 原生入口 |
| --- | --- |
| Tac-LeWM 微调 | `python -m tacmind0.tactile.finetune --help` |
| TacMind-0 策略训练 | `python -m tacmind0 --task train --help` |
| Tac-FRS | `python -m tacmind0.tac_frs.training --help` |

微调用 `--weights` 指定预训练权重，`--resources` 指定配套配置目录。恢复优化器状态需要原跑次的完整 episode 集合。
策略训练需要基础策略目录、微调后的 `encoder.pt` 和 `backbone_config.json`，以及 episode JSONL 和图像目录。
Tac-FRS 需要完整的微调世界模型，不能只提供 encoder。

### 策略服务

启用[推理环境](../README.zh-CN.md#tacmind0-inference)，指定包含 `norm_stats.json` 的已训练策略或 Tac-FRS bundle。

```bash
source policy/TacMind-0/.venv-inference/bin/activate
python -m tacmind0 --task inference \
  --model-config.model-name-or-path /path/to/policy_or_frs_bundle
```

默认端口为 `7897`，用 `--inference-config.port` 修改。

```python
from tacmind0.policy.client import TacMind0Client

client = TacMind0Client("http://127.0.0.1:7897")
client.reset(lane=0)
# 每个仿真步都提供左右 Deformation 图像，frame_index 从 0 连续递增。
client.observe(left_deformation, right_deformation, frame_index=0, lane=0)
actions = client.infer(agentview, wrist, state, prompt, lane=0)
```

输入 RGB `uint8` 图像和 8 维关节及夹爪状态 `state`。返回的物理动作形状为 `(H, 8)`。
执行已有动作块时仍须每步调用 `observe()`。并行环境使用独立 `lane`。
Tac-FRS 使用 `tacmind0.tac_frs.client.TacFRSClient`，每回合开始时 `reset()`，结束使用时 `close(lane=0)`。

<a id="multitask"></a>
### 多任务策略训练

按[预训练数据格式](#taclewm-pretraining)准备多任务数据，以及 Tac-LeWM 和 OpenDM 0.5 预训练权重。在配置中填写实际路径。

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

默认全局 batch 32，训练 100000 步，每 10000 步保存至 `output/policy/checkpoint-N`。
支持 1、2、4、8、16、32 个进程。`进程数 × per_device_batch_size` 必须整除 32。
中断后用同一配置重新运行 `train` 即可恢复。要生成适用于统一入口的单任务评估权重，请使用[多阶段训练](#tacmind0-policy-training)。

每个 DataLoader worker 会复用已处理的触觉帧。也可以在 `prepare` 后预生成磁盘缓存，
训练会读取同一输出目录下的 `tactile_cache`。缓存每对触觉帧约占 10.3 KiB。

```bash
python -m policy.tacmind0.train_multitask_lerobot --config /path/to/direct.json cache-tactile
```

可通过配置中的 `recipe.trainer_config` 启用按批对齐和 DDP 调优。

```json
{
  "pad_to_multiple_of": 64,
  "ddp_bucket_cap_mb": 128,
  "ddp_gradient_as_bucket_view": true
}
```

`pad_to_multiple_of` 按批内最长序列向上对齐，继续受 `model_max_length` 上限约束。
`dataloader_num_workers` 和 `dataloader_prefetch_factor` 也可在同一配置段调整。

<h1 align="center"><img src="docs/media/tacmind.svg" width="28" height="28" alt=""> TacMind</h1>

<p align="center"><b>面向机器人操作的触觉交互评测与建模</b></p>

<p align="center">
  Jiaxin Shi<sup>1,4</sup> · Zibin Wu<sup>2,4</sup> · Yichi Zhang<sup>3,4</sup> · Jianghua Duan<sup>4</sup> · Siyu Zhu<sup>5</sup> · Weihao Yuan<sup>4,6</sup>
</p>

<p align="center">
  <sup>1</sup> 上海交通大学 · <sup>2</sup> 香港科技大学<br>
  <sup>3</sup> 哈尔滨工业大学 · <sup>4</sup> Daimon Robotics<br>
  <sup>5</sup> 复旦大学 · <sup>6</sup> 南京大学
</p>

<p align="center">
  <a href="https://tacmind-bench.github.io/"><img src="docs/media/link-website.svg" height="40" alt="项目主页"></a>
  <a href="https://arxiv.org/abs/2611.00455"><img src="docs/media/link-arxiv.svg" height="40" alt="arXiv 论文"></a>
  <a href="https://huggingface.co/datasets/JiaxinShi/TacMind-Bench"><img src="docs/media/link-huggingface.svg" height="40" alt="Hugging Face 数据集"></a>
  <a href="https://modelscope.cn/datasets/shijiaxin/TacMind-Bench"><img src="docs/media/link-modelscope.svg" height="40" alt="ModelScope 数据集"></a>
</p>

<p align="center"><a href="README.md">English</a> · 简体中文</p>

<p align="center">
  <a href="#news">动态</a> · <a href="#todo">TODO</a> · <a href="#highlights">亮点</a> · <a href="#benchmark">Benchmark</a> · <a href="#installation">安装</a> · <a href="#policy-evaluation">评测</a> · <a href="#data">数据</a> · <a href="#train">训练</a> · <a href="#citation">引用</a>
</p>

<a id="news"></a>
## 📢 项目动态

- **2026-12-01** · 论文和榜单成绩已更新。[arXiv v2](https://arxiv.org/abs/2611.00455v2) · [🏆 完整榜单](https://tacmind-bench.github.io/#leaderboard)
- **2026-11-24** · 修复了数据采集、训练和评估流程中的缺陷，以及部分任务中物体穿模等仿真问题。
- **2026-10-30** · 宣布将分阶段开源 TacMind-Bench。

<a id="todo"></a>
## 📋 TODO

- 扩展对更多触觉传感器的支持。
- 增加以触觉交互为核心的任务。

<a id="benchmark"></a>
## 🦾 TacMind-Bench

TacMind-Bench 提供 28 项 Standard 和 100 项 Extra 触觉操作任务，支持 GelSight Mini（GSmini）和 Daimon 两种触觉传感器。

[🎬 演示](https://tacmind-bench.github.io/#demo) · [🏆 排行榜](https://tacmind-bench.github.io/#leaderboard)

<a id="highlights"></a>
<a id="亮点"></a>
### 🔥 亮点

- **丰富的任务与接触行为。** 任务涵盖精密操作、触觉辨识和动态交互，涉及 11 类接触行为。部分任务明确约束接触方式和时序。Standard 示范包含两种传感器的记录。
- **受控评测。** Standard 任务支持光照、相机视角和物体尺寸共 12 种扰动。在相同的留出种子下比较，可以分析各项变化对策略的影响。
- **借助 Agent 扩展任务。** 研究者可用编码助手基于现有任务定义，设计新的交互场景和接触行为。

<a id="usage-guide"></a>
<a id="installation"></a>
## 🛠️ 安装环境与资产

使用 Linux x86_64、Conda 和 Git LFS。采集和评估还需兼容 Isaac 的 GPU。
从仓库根目录运行命令。

以下步骤使用 Ubuntu 22.04、CUDA 12.8、Isaac Lab 2.3.2 和 Isaac Sim 5.1.0。

### 基础环境

```bash
git clone https://github.com/Tacmind-Bench/TacMind.git
cd TacMind
conda create -n tacmind python=3.11.16 pip
conda activate tacmind
git lfs install
git lfs pull
python -m pip install -e .
```

<a id="training-and-evaluation"></a>
### 转换与训练依赖

数据转换和 ACT/DP 训练与评测需要这组依赖。安装系统 `ffmpeg`，在未加载 Isaac 的终端运行以下命令。

```bash
conda activate tacmind
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r benchmark/config/learning.txt
python -m pip install --no-deps lerobot==0.4.4
```

<a id="simulation-environment"></a>
### 仿真依赖

安装 NVIDIA 驱动、含 `nvcc` 的 CUDA 12.8 工具包，
以及系统工具 `cmake`、`build-essential`、`ffmpeg`、`git-lfs` 和 `unzip`。
从[官方下载页](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/download.html)下载
**Isaac Sim 5.1.0 Linux x86_64 standalone ZIP**，先创建 `data/downloads/` 目录，再保存为
`data/downloads/isaac-sim-standalone-5.1.0-linux-x86_64.zip`。

```bash
export TACMIND_ISAAC_SIM="$HOME/isaacsim-5.1.0"
mkdir -p "$TACMIND_ISAAC_SIM"
unzip data/downloads/isaac-sim-standalone-5.1.0-linux-x86_64.zip -d "$TACMIND_ISAAC_SIM"
(cd "$TACMIND_ISAAC_SIM" && ./post_install.sh)
```

```bash
conda activate tacmind
mkdir -p third_party
git clone https://github.com/isaac-sim/IsaacLab.git third_party/IsaacLab
git -C third_party/IsaacLab checkout b0542fe2d45bf91c4e1d9ef6952b9c709c80b4e8
ln -s "$TACMIND_ISAAC_SIM" third_party/IsaacLab/_isaac_sim
./third_party/IsaacLab/isaaclab.sh --install none
```

安装器可能改变 Torch 版本。安装完成后恢复指定的 Torch 版本，再安装仿真依赖。

```bash
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r benchmark/config/simulation.txt
```

编译 cuRobo 时需要使用 Isaac 环境脚本加载的库。

```bash
git clone https://github.com/NVlabs/curobo.git third_party/curobo
git -C third_party/curobo checkout 78fd485fa82d9b9a063fb4985e371814587e666a
python -m benchmark.tools.curobo_patch --source third_party/curobo
python -m pip install 'setuptools-scm>=6.2' wheel ninja
tacmind_root="$PWD"
source third_party/IsaacLab/_isaac_sim/setup_conda_env.sh
cd "$tacmind_root"
python -m pip install --no-build-isolation ./third_party/curobo
```

<a id="run-terminals"></a>
### 运行终端

仿真结束后请另开终端运行训练。仿真终端加载 Isaac 自带的库，训练终端使用上方安装的 PyTorch 2.10。

<a id="learning-terminal"></a>
#### 转换与训练

```bash
conda activate tacmind
```

<a id="simulation-terminal"></a>
#### 采集与评估

```bash
conda activate tacmind
tacmind_root="$PWD"
source third_party/IsaacLab/_isaac_sim/setup_conda_env.sh
cd "$tacmind_root"
export HEADLESS=1 LIVESTREAM=0
```

通过 `CUDA_VISIBLE_DEVICES` 选择分配的 GPU，评估使用逻辑设备 `cuda:0`。

<a id="assets"></a>
### 仿真资产

[资产清单](benchmark/config/asset_manifest.json) 固定了两个镜像的归档路径和提交版本。
从 [Hugging Face](https://huggingface.co/datasets/JiaxinShi/TacMind-Bench/resolve/ff6a6b86c35d3bbd86587d6772793c56ab2bbfab/assets/tacmind-assets-2026-11-27.tar.gz) 或 [ModelScope](https://modelscope.cn/datasets/shijiaxin/TacMind-Bench/resolve/de16a069826c9087682d8b00f8c00db366819e67/assets/tacmind-assets-2026-11-27.tar.gz) 下载同一份仿真资产归档。
从所用镜像下载 SHA-256 校验文件。 [Hugging Face](https://huggingface.co/datasets/JiaxinShi/TacMind-Bench/resolve/ff6a6b86c35d3bbd86587d6772793c56ab2bbfab/assets/tacmind-assets-2026-11-27.sha256) · [ModelScope](https://modelscope.cn/datasets/shijiaxin/TacMind-Bench/resolve/de16a069826c9087682d8b00f8c00db366819e67/assets/tacmind-assets-2026-11-27.sha256)
在下载目录运行 `sha256sum -c tacmind-assets-2026-11-27.sha256`。解压至 `data/downloads/tacmind-assets/`，确保该目录直接包含 `assets/`，再在仿真终端导入。

```bash
tacmind assets import --source data/downloads/tacmind-assets
```

启动场景前先完成资产导入。替换已有资产时，先移开原文件再导入。

<a id="policy-evaluation"></a>
## 🧪 用已有 checkpoint 评测

使用手头已有的完整 checkpoint，或按[训练指南](#train)在本地生成。复制 checkpoint 时，保留含数据来源信息的 `train_config.json`、模型配置、权重和归一化文件。

<a id="policies"></a>
<a id="supported-policies"></a>
<a id="source-and-environment-setup"></a>
<a id="checkpoint-layouts"></a>

| 策略 | Checkpoint 目录 | 推理环境 |
| --- | --- | --- |
| ACT / Diffusion Policy | `checkpoints/<step>/pretrained_model/` | 仿真终端，Conda 环境已安装[转换与训练依赖](#training-and-evaluation) |
| ACT Tactile | `checkpoints/last/` 或 `checkpoints/<六位步数>/` | [转换与训练依赖](#training-and-evaluation)及配置指定的解释器 |
| OpenPI / N0-VTLA | `checkpoints/tacmind/run/<step>/` | [OpenPI](policy/openpi/README.md)或 [N0-VTLA](policy/n0-vtla/docs/INSTALL.md) |
| OpenDM | `checkpoints/checkpoint-<step>/` 或最后的 `checkpoints/` | [OpenDM](policy/opendm/README.zh-CN.md) |
| TacMind-0 | `stages.json` 中的 Policy 或 Tac-FRS 路径，通常为 `frs/checkpoint-10000/` | [TacMind-0 推理环境](#tacmind0-inference) |

独立推理环境的解释器路径变化时，用 `--policy-python /path/to/python` 覆盖。安装模型依赖时使用本仓库已有的模型源码目录。

### 普通评测

在[仿真终端](#simulation-terminal)设置 checkpoint 路径。比较 checkpoint 时，使用相同的仓库版本、留出种子和评测条件。

```bash
checkpoint=/path/to/checkpoints/last/pretrained_model
tacmind learning evaluate --checkpoint "$checkpoint" \
  --episodes 20 --seed-start 10000 --output-dir data/eval/nominal --dry-run

CUDA_VISIBLE_DEVICES=0 tacmind learning evaluate --checkpoint "$checkpoint" \
  --episodes 20 --seed-start 10000 --output-dir data/eval/nominal \
  --headless --device cuda:0
```

使用新目录或空目录保存结果。`results.json` 的 `score_complete` 为 `true` 时，`success_rate` 表示成功回合的比例。其他选项见 `tacmind learning evaluate --help`。

<a id="robustness-evaluation"></a>
### 扰动评测

Standard 任务加 `--perturb` 并使用单独的输出目录，可用相同种子运行全部 12 种扰动。顶层报告列出各条件的 `results.json`。Extra 任务使用普通评测。

<a id="tacmind0-inference"></a>
### TacMind-0 推理环境

默认 TensorRT + CUDA Graph 后端需要支持 CUDA 13.0 的驱动。在未加载 Isaac 的新终端中准备独立推理环境，已有 `tacmind0-python` 时从第二条命令开始。

```bash
conda create -n tacmind0-python python=3.12 pip
conda run -n tacmind0-python python -m venv policy/TacMind-0/.venv-inference
policy/TacMind-0/.venv-inference/bin/python -m pip install -r policy/TacMind-0/requirements-tensorrt.txt
policy/TacMind-0/.venv-inference/bin/python -m pip install --no-deps -e policy/TacMind-0
```

在仿真终端运行评测时，加上 `--policy-python "$PWD/policy/TacMind-0/.venv-inference/bin/python"`。

<a id="data"></a>
## 📦 获取和转换示范

**下载。** 从 [Hugging Face](https://huggingface.co/datasets/JiaxinShi/TacMind-Bench/tree/main/releases/gsmini/hdf5)或 [ModelScope](https://modelscope.cn/datasets/shijiaxin/TacMind-Bench)下载 GSmini Standard 任务的 `collection.json` 和 HDF5 tar 分片。按任务目录中的 README 将分片解压到 `collection.json` 所在目录。Precision 0 转换模板选取 100 条示范，需要全部十个分片。

<a id="collection"></a>
**自行采集。** 在[仿真终端](#simulation-terminal)采集 100 条 Precision 0 成功示范。`--gpu` 使用 `CUDA_VISIBLE_DEVICES` 选定的 GPU 编号或 UUID。需要换任务时用 `tacmind catalog` 查询。

```bash
CUDA_VISIBLE_DEVICES=0 python -m benchmark.expert.collection_queue \
  --task precision 0 --gpu 0 --target 100 \
  --output data/expert/gsmini/precision0_100
```

采集逐条回放验证，`summary.json` 的 `status="complete"` 后可用 `collection.json` 转换。停止后运行原命令可续采，更换任务或配置时使用新目录。单独回放使用 `tacmind replay path/to/episode.hdf5 --headless --device cuda:0`。

<a id="dataset-conversion"></a>
<a id="数据转换"></a>
### 转换为 LeRobot

在[训练终端](#learning-terminal)复制[转换模板](examples/learning/convert_precision0.json)。

```bash
mkdir -p tmp
cp examples/learning/convert_precision0.json tmp/convert_precision0.json
```

模板默认使用上方命令采集的清单，下载数据时需修改 `collection_manifest`。`dataset_root` 须为新目录或空目录。训练配置中的 `dataset.root` 和 `dataset.repo_id` 应分别与转换配置中的 `dataset_root` 和 `repo_id` 一致。配置路径相对于仓库根目录，录制路径相对于清单目录。用于 TacMind-0 时保留 `include_deformation: true`。

```bash
tacmind learning convert --config tmp/convert_precision0.json
```

<a id="train"></a>
<a id="tacmind-0"></a>
<a id="taclewm-pretraining"></a>
## 📈 训练策略

[训练指南](docs/training.zh-CN.md)包含 TacMind-0 的 [Tac-LeWM 预训练](docs/training.zh-CN.md#taclewm-pretraining)和目标任务训练，以及其他模型训练和 ACT/DP 断点恢复。

<a id="citation"></a>
## 📚 引用

```bibtex
@misc{shi2026tacmindbenchmarkingmodelingtactile,
      title={TacMind: Benchmarking and Modeling Tactile Interaction for Robotic Manipulation},
      author={Jiaxin Shi and Zibin Wu and Yichi Zhang and Jianghua Duan and Siyu Zhu and Weihao Yuan},
      year={2026},
      eprint={2611.00455},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2611.00455},
}
```

<a id="acknowledgements"></a>
## 致谢

感谢以下项目的贡献者开放软件、数据集、模型和研究成果。

[Isaac Sim](https://github.com/isaac-sim/IsaacSim) · [Isaac Lab](https://github.com/isaac-sim/IsaacLab) · [cuRobo](https://github.com/NVlabs/curobo) · [Newton](https://github.com/newton-physics/newton) ·
[RoboLab](https://github.com/NVlabs/RoboLab) · [EmbodiedSWE](https://github.com/EmbodiedSWE/EmbodiedSWE) · [Tabero](https://nathanwu7.github.io/Tabero/) · [UniVTAC](https://github.com/univtac/UniVTAC) ·
[ManiFeel](https://github.com/purdue-mars/manifeel) · [LeRobot](https://github.com/huggingface/lerobot) · [OpenPI](https://github.com/Physical-Intelligence/openpi) · [OpenDM](https://github.com/dexmal/opendm) ·
[N0-VTLA](https://github.com/neoteai/N0-VTLA) · [Daimon-Infinity](https://github.com/dmrobot-admin/Daimon-Infinity)

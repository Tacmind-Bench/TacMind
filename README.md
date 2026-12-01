<h1 align="center"><img src="docs/media/tacmind.svg" width="28" height="28" alt=""> TacMind</h1>

<p align="center"><b>Benchmarking and Modeling Tactile Interaction<br>for Robotic Manipulation</b></p>

<p align="center">
  Jiaxin Shi<sup>1,4</sup> · Zibin Wu<sup>2,4</sup> · Yichi Zhang<sup>3,4</sup> · Jianghua Duan<sup>4</sup> · Siyu Zhu<sup>5</sup> · Weihao Yuan<sup>4,6</sup>
</p>

<p align="center">
  <sup>1</sup> Shanghai Jiao Tong University · <sup>2</sup> The Hong Kong University of Science and Technology<br>
  <sup>3</sup> Harbin Institute of Technology · <sup>4</sup> Daimon Robotics<br>
  <sup>5</sup> Fudan University · <sup>6</sup> Nanjing University
</p>

<p align="center">
  <a href="https://tacmind-bench.github.io/"><img src="docs/media/link-website.svg" height="40" alt="Project website"></a>
  <a href="https://arxiv.org/abs/2611.00455"><img src="docs/media/link-arxiv.svg" height="40" alt="arXiv paper"></a>
  <a href="https://huggingface.co/datasets/JiaxinShi/TacMind-Bench"><img src="docs/media/link-huggingface.svg" height="40" alt="Hugging Face datasets"></a>
  <a href="https://modelscope.cn/datasets/shijiaxin/TacMind-Bench"><img src="docs/media/link-modelscope.svg" height="40" alt="ModelScope datasets"></a>
</p>

<p align="center">English · <a href="README.zh-CN.md">简体中文</a></p>

<p align="center">
  <a href="#news">News</a> · <a href="#todo">TODO</a> · <a href="#highlights">Highlights</a> · <a href="#benchmark">Benchmark</a> · <a href="#installation">Install</a> · <a href="#policy-evaluation">Evaluate</a> · <a href="#data">Data</a> · <a href="#train">Train</a> · <a href="#citation">Citation</a>
</p>

<a id="news"></a>
## 📢 News

- **2026-12-01** · Updated the paper and leaderboard scores. [arXiv v2](https://arxiv.org/abs/2611.00455v2) · [🏆 Full leaderboard](https://tacmind-bench.github.io/#leaderboard)
- **2026-11-24** · Fixed bugs in data collection, training, and evaluation, and addressed object interpenetration and other simulation issues in some tasks.
- **2026-10-30** · Announced plans to open-source TacMind-Bench in stages.

<a id="todo"></a>
## 📋 TODO

- Extend support to additional tactile sensors.
- Add more tasks centered on tactile interaction.

<a id="benchmark"></a>
## 🦾 TacMind-Bench

TacMind-Bench provides 28 Standard and 100 Extra tactile manipulation tasks and supports GelSight Mini (GSmini) and Daimon tactile sensors.

[🎬 Demo](https://tacmind-bench.github.io/#demo) · [🏆 Leaderboard](https://tacmind-bench.github.io/#leaderboard)

<a id="highlights"></a>
### 🔥 Highlights

- **Broad task coverage.** The tasks span 11 contact behaviors across precision manipulation, tactile recognition, and dynamic interaction. Selected tasks specify how and when contact must occur. Standard demonstrations include recordings from both sensor types.
- **Controlled evaluation.** Standard tasks support 12 perturbations of lighting, camera viewpoint, and object scale. Using the same held-out seeds helps isolate the effect of each change.
- **Extensible with agents.** Use coding agents to build on existing task definitions and develop new interaction scenarios for the contact behaviors you want to study.

<a id="usage-guide"></a>
<a id="installation"></a>
## 🛠️ Install the environment and assets

Use Linux x86_64, Conda and Git LFS. Collection and evaluation also need an
Isaac-compatible GPU. Run commands from the repository root.

The setup below uses Ubuntu 22.04, CUDA 12.8, Isaac Lab 2.3.2 and Isaac Sim 5.1.0.

### Base environment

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
### Learning dependencies

Install system `ffmpeg` and run the following in a fresh terminal for data conversion and ACT/DP training or evaluation.

```bash
conda activate tacmind
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r benchmark/config/learning.txt
python -m pip install --no-deps lerobot==0.4.4
```

<a id="simulation-environment"></a>
### Simulation dependencies

Install the NVIDIA driver and CUDA 12.8 toolkit with `nvcc`.
System tools include `cmake`, `build-essential`, `ffmpeg`, `git-lfs` and `unzip`.
Download the **Isaac Sim 5.1.0 Linux x86_64 standalone ZIP** from the
[official download page](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/download.html)
and save it as `data/downloads/isaac-sim-standalone-5.1.0-linux-x86_64.zip`. Create the `data/downloads/` directory first.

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

The installer can change the Torch version. Restore the pinned version and install the simulation dependencies.

```bash
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r benchmark/config/simulation.txt
```

Building cuRobo requires the libraries loaded by Isaac's environment script.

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
### Run terminals

Use a fresh terminal for learning after running simulation. The simulation shell loads Isaac's bundled libraries, and the learning shell uses the PyTorch 2.10 installation above.

<a id="learning-terminal"></a>
#### Conversion and training

```bash
conda activate tacmind
```

<a id="simulation-terminal"></a>
#### Collection and evaluation

```bash
conda activate tacmind
tacmind_root="$PWD"
source third_party/IsaacLab/_isaac_sim/setup_conda_env.sh
cd "$tacmind_root"
export HEADLESS=1 LIVESTREAM=0
```

Set `CUDA_VISIBLE_DEVICES` to your allocated GPU; evaluation uses logical `cuda:0`.

<a id="assets"></a>
### Simulation assets

The [asset manifest](benchmark/config/asset_manifest.json) pins the archive and revision for each mirror.
Download the same simulation assets from [Hugging Face](https://huggingface.co/datasets/JiaxinShi/TacMind-Bench/resolve/ff6a6b86c35d3bbd86587d6772793c56ab2bbfab/assets/tacmind-assets-2026-11-27.tar.gz) or [ModelScope](https://modelscope.cn/datasets/shijiaxin/TacMind-Bench/resolve/de16a069826c9087682d8b00f8c00db366819e67/assets/tacmind-assets-2026-11-27.tar.gz).
Get the corresponding SHA-256 file from [Hugging Face](https://huggingface.co/datasets/JiaxinShi/TacMind-Bench/resolve/ff6a6b86c35d3bbd86587d6772793c56ab2bbfab/assets/tacmind-assets-2026-11-27.sha256) or [ModelScope](https://modelscope.cn/datasets/shijiaxin/TacMind-Bench/resolve/de16a069826c9087682d8b00f8c00db366819e67/assets/tacmind-assets-2026-11-27.sha256).
Run `sha256sum -c tacmind-assets-2026-11-27.sha256` from the download directory. Extract the archive to
`data/downloads/tacmind-assets/`, with `assets/` directly inside. Run the import in the simulation terminal.

```bash
tacmind assets import --source data/downloads/tacmind-assets
```

Complete the asset import before starting scenes. To replace an existing asset, move it aside before importing.

<a id="policy-evaluation"></a>
## 🧪 Evaluate an existing checkpoint

Use a complete checkpoint you already have or [train one locally](#train). Keep `train_config.json` with its saved dataset provenance, the model configuration, weights and normalization files.

<a id="policies"></a>
<a id="supported-policies"></a>
<a id="source-and-environment-setup"></a>
<a id="checkpoint-layouts"></a>

| Policy | Checkpoint directory | Inference environment |
| --- | --- | --- |
| ACT / Diffusion Policy | `checkpoints/<step>/pretrained_model/` | Simulation terminal with [learning dependencies](#training-and-evaluation) installed in the Conda environment |
| ACT Tactile | `checkpoints/last/` or `checkpoints/<six-digit-step>/` | [Learning dependencies](#training-and-evaluation) and the configured interpreter |
| OpenPI / N0-VTLA | `checkpoints/tacmind/run/<step>/` | [OpenPI](policy/openpi/README.md) or [N0-VTLA](policy/n0-vtla/docs/INSTALL.md) |
| OpenDM | `checkpoints/checkpoint-<step>/` or final `checkpoints/` | [OpenDM](policy/opendm/README.md) |
| TacMind-0 | Policy or Tac-FRS path in `stages.json`, typically `frs/checkpoint-10000/` | [TacMind-0 inference setup](#tacmind0-inference) |

For policies with a separate interpreter, use `--policy-python /path/to/python` to override the saved path. Use the model sources already present in the checkout when following model setup instructions.

### Nominal evaluation

In the [simulation terminal](#simulation-terminal), set the checkpoint path. Compare checkpoints using the same repository revision, held-out seeds and conditions.

```bash
checkpoint=/path/to/checkpoints/last/pretrained_model
tacmind learning evaluate --checkpoint "$checkpoint" \
  --episodes 20 --seed-start 10000 --output-dir data/eval/nominal --dry-run

CUDA_VISIBLE_DEVICES=0 tacmind learning evaluate --checkpoint "$checkpoint" \
  --episodes 20 --seed-start 10000 --output-dir data/eval/nominal \
  --headless --device cuda:0
```

Use a new or empty output directory. When `score_complete` is `true`, `success_rate` in `results.json` is the fraction of successful episodes. See `tacmind learning evaluate --help` for other options.

<a id="robustness-evaluation"></a>
### Robustness evaluation

For Standard tasks, add `--perturb` and use a separate output directory to run all 12 perturbations with the same seeds. The top-level report lists each condition's `results.json`. Use nominal evaluation for Extra tasks.

<a id="tacmind0-inference"></a>
### TacMind-0 inference setup

The default TensorRT + CUDA Graph backend needs a driver that supports CUDA 13.0. In a fresh terminal without Isaac, create the `tacmind0-python` environment if needed and install the separate inference environment.

```bash
conda create -n tacmind0-python python=3.12 pip
conda run -n tacmind0-python python -m venv policy/TacMind-0/.venv-inference
policy/TacMind-0/.venv-inference/bin/python -m pip install -r policy/TacMind-0/requirements-tensorrt.txt
policy/TacMind-0/.venv-inference/bin/python -m pip install --no-deps -e policy/TacMind-0
```

Run evaluation from the simulation terminal with `--policy-python "$PWD/policy/TacMind-0/.venv-inference/bin/python"`.

<a id="data"></a>
## 📦 Get and convert demonstrations

**Download.** Get a GSmini Standard task's `collection.json` and its HDF5 tar shards from [Hugging Face](https://huggingface.co/datasets/JiaxinShi/TacMind-Bench/tree/main/releases/gsmini/hdf5) or [ModelScope](https://modelscope.cn/datasets/shijiaxin/TacMind-Bench). Extract the shards into the directory containing `collection.json`, following the task's README. The Precision 0 conversion template selects 100 episodes and requires all ten shards.

<a id="collection"></a>
**Collect.** In the [simulation terminal](#simulation-terminal), collect 100 successful Precision 0 demonstrations. Set `--gpu` to the GPU index or UUID selected by `CUDA_VISIBLE_DEVICES`. Use `tacmind catalog` to choose another task.

```bash
CUDA_VISIBLE_DEVICES=0 python -m benchmark.expert.collection_queue \
  --task precision 0 --gpu 0 --target 100 \
  --output data/expert/gsmini/precision0_100
```

Collection verifies each episode by replay. Convert using `collection.json` once `summary.json` reports `status="complete"`. Rerun the same command to resume a stopped job and use a new directory for a different task or configuration. To replay a recording separately, run `tacmind replay path/to/episode.hdf5 --headless --device cuda:0`.

<a id="dataset-conversion"></a>
### Convert to LeRobot

In the [learning terminal](#learning-terminal), copy the [example configuration](examples/learning/convert_precision0.json).

```bash
mkdir -p tmp
cp examples/learning/convert_precision0.json tmp/convert_precision0.json
```

The template uses the collection from the command above. For downloaded data, set `collection_manifest` to the downloaded manifest. Set `dataset_root` to a new or empty directory, then use `dataset_root` and `repo_id` as `dataset.root` and `dataset.repo_id` in the training configuration. Config paths are relative to the repository root and recording paths to the manifest. Keep `include_deformation: true` for TacMind-0.

```bash
tacmind learning convert --config tmp/convert_precision0.json
```

<a id="train"></a>
<a id="tacmind-0"></a>
<a id="taclewm-pretraining"></a>
## 📈 Train a policy

The [training guide](docs/training.md) covers TacMind-0's [Tac-LeWM pretraining](docs/training.md#taclewm-pretraining) and target-task training, plus baseline training and ACT/DP checkpoint resumption.

<a id="citation"></a>
## 📚 Citation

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
## Acknowledgements

We thank these project communities for making their software, data, models, and research available.

[Isaac Sim](https://github.com/isaac-sim/IsaacSim) · [Isaac Lab](https://github.com/isaac-sim/IsaacLab) · [cuRobo](https://github.com/NVlabs/curobo) · [Newton](https://github.com/newton-physics/newton) ·
[RoboLab](https://github.com/NVlabs/RoboLab) · [EmbodiedSWE](https://github.com/EmbodiedSWE/EmbodiedSWE) · [Tabero](https://nathanwu7.github.io/Tabero/) · [UniVTAC](https://github.com/univtac/UniVTAC) ·
[ManiFeel](https://github.com/purdue-mars/manifeel) · [LeRobot](https://github.com/huggingface/lerobot) · [OpenPI](https://github.com/Physical-Intelligence/openpi) · [OpenDM](https://github.com/dexmal/opendm) ·
[N0-VTLA](https://github.com/neoteai/N0-VTLA) · [Daimon-Infinity](https://github.com/dmrobot-admin/Daimon-Infinity)

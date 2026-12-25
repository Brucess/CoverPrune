# CoverPrune: Coverage-Driven Token Pruning for 3D VLMs via Optimal Transport

We present **CoverPrune**, a training-free method for pruning visual tokens in 3D VLMs. CoverPrune uses optimal transport to preserve visual evidence across views. **CoverPrune-Lite** speeds up token selection with local matching.

On [VSI-Bench](paper_logs/table2/paper.csv), CoverPrune retains **92.4%** of GS-Reasoner's full-token score with **20%** of the visual tokens.

Peng Ling, Yingda Yin, Lingting Zhu, Weikai Chen, Shengju Qian, Zeyu Hu, Xin Wang, Wenming Yang

[![Paper](https://img.shields.io/badge/Paper-arXiv-b31b1b.svg)](https://arxiv.org/abs/2608.13226)
[![Evaluation Logs](https://img.shields.io/badge/Evaluation-Logs-blue.svg)](#results)
[![License](https://img.shields.io/badge/License-Apache_2.0-green.svg)](LICENSE)

## Setup

We use [Conda](https://docs.conda.io/projects/conda/en/stable/user-guide/install/linux.html) on Linux x86-64 with an NVIDIA GPU that supports FlashAttention 2. Install `unzip` for VSI-Bench and `g++` for CUT3R.

From the repository root, run the setup script to create both environments.

```bash
bash scripts/setup_env.sh all
```

For a single model, replace `all` with `gs_reasoner` or `vlm3r`.

## Model Weights

Download the checkpoints for your experiments and follow the [directory layout](docs/data.md).

- **Tables 1 and 2** — [GS-Reasoner](https://huggingface.co/ymccccc/GS-Reasoner)
- **Table 3** — [LLaVA-Video-7B-Qwen2](https://huggingface.co/lmms-lab/LLaVA-Video-7B-Qwen2), [VLM-3R LoRA](https://huggingface.co/Journey9ni/vlm-3r-llava-qwen2-lora), and [CUT3R](https://drive.google.com/file/d/1Asz-ZB3FfpzZYwunhQvNPZEUA8XUNAYD/view)

## Data Preparation

- **Table 1** uses ScanNet RGB-D frames and the Scan2Cap, ScanQA, and SQA3D annotations from [GS-Reasoner-Data](https://huggingface.co/datasets/ymccccc/GS-Reasoner-Data).
- **Tables 2 and 3** share the [VSI-Bench](https://huggingface.co/datasets/nyu-visionx/VSI-Bench) test set. Download the [VGGT-SLAM geometry](https://huggingface.co/datasets/ymccccc/vggt_slam_processed_data) and link the RGB frames from ScanNet, ScanNet++, and ARKitScenes.

Follow the [data guide](docs/data.md) to prepare `data/`. Activate `coverprune-gs` or `coverprune-vlm3r` and verify the annotations and sampled frames against the [SHA-256 checksums](checksums/).

```bash
# Table 1
python -m evaluation.verify_data --task scan2cap scanqa sqa3d --scenes

# Tables 2 and 3
python -m evaluation.verify_data --task vsibench --scenes
```

## Evaluation

Each command evaluates **CoverPrune** and **CoverPrune-Lite** at all token retention ratios reported in the corresponding table.

```bash
conda activate coverprune-gs

# Table 1 (Scan2Cap, ScanQA, and SQA3D)
python -m evaluation.table table1 --run

# Table 2 (VSI-Bench)
python -m evaluation.table table2 --run
```

```bash
conda activate coverprune-vlm3r

# Table 3 (VSI-Bench)
python -m evaluation.table table3 --run
```

Add `--gpus 4` to use four GPUs. To resume an interrupted run, repeat the same command.

## Results

Results are saved to `outputs/<table>/<task>/<method>-<ratio>/metrics.json`. Vanilla scores are from the original model papers.

- [`paper_logs/`](paper_logs/) contains the original evaluation logs for [Table 1](paper_logs/table1/paper.csv), [Table 2](paper_logs/table2/paper.csv), and [Table 3](paper_logs/table3/paper.csv).
- [`pre_release_reproduction/`](pre_release_reproduction/) contains the results of our full pre-release rerun of CoverPrune and CoverPrune-Lite.

## Acknowledgements

We thank the authors of [GS-Reasoner](https://github.com/WU-CVGL/GS-Reasoner) and [VLM-3R](https://github.com/VITA-Group/VLM-3R) for sharing their code and models.

## Citation

```bibtex
@inproceedings{ling2026coverprune,
  title={CoverPrune: Coverage-driven token pruning for 3D VLMs via optimal transport},
  author={Ling, Peng and Yin, Yingda and Zhu, Lingting and Chen, Weikai and Qian, Shengju and Hu, Zeyu and Wang, Xin and Yang, Wenming},
  booktitle={European Conference on Computer Vision},
  pages={499--516},
  year={2026},
  organization={Springer}
}
```

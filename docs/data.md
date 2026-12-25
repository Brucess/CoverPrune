# Model Weights and Data

After [setup](../README.md#setup), activate `coverprune-gs` for Tables 1 and 2 or `coverprune-vlm3r` for Table 3. Run all commands from the repository root.

- **Table 1** — [GS-Reasoner](#gs-reasoner), [task annotations](#table-1-annotations), and [ScanNet frames](#scene-frames)
- **Table 2** — [GS-Reasoner](#gs-reasoner), [scene frames](#scene-frames), [VGGT-SLAM geometry](#vggt-slam-geometry), and [VSI-Bench questions](#vsi-bench-questions)
- **Table 3** — [VLM-3R](#vlm-3r) and the same data as Table 2

## Directory Layout

```text
data/
├── models/
│   ├── GS-Reasoner/
│   ├── LLaVA-NeXT-Video-7B-Qwen2/
│   └── vlm-3r-llava-qwen2-lora/
├── GS-Reasoner-Data/general_3d_tasks/
│   ├── scan2cap_val_llava_style.json
│   ├── scanqa_val_llava_style.json
│   └── sqa3d_test_llava_style.json
├── processed_data/
│   ├── scannet/
│   ├── scannetpp/
│   └── arkitscenes/
├── vggt_slam_processed_data/
│   ├── scannet/
│   ├── scannetpp/
│   └── arkitscenes/
└── vsibench.json
third_party/CUT3R/src/cut3r_512_dpt_4_64.pth
```

Downloads go to `data/`. To use existing files, link them here or specify their location with `DATA_ROOT` or `--data-root` during evaluation and verification.

## Model Weights

Both environments include `huggingface-cli`. The revisions below match the [SHA-256 checksums](#verification). The evaluator checks `data/models/` before downloading from Hugging Face. Set `HF_HOME` to change the cache directory.

### GS-Reasoner

For Tables 1 and 2, download the full [GS-Reasoner checkpoint](https://huggingface.co/ymccccc/GS-Reasoner). Use `--model-path` to specify a different directory or Hub ID.

```bash
huggingface-cli download ymccccc/GS-Reasoner \
  --revision cbac23fda2565d3014d50aef1330519357bd5f4b --local-dir data/models/GS-Reasoner
```

### VLM-3R

For Table 3, download [LLaVA-Video-7B-Qwen2](https://huggingface.co/lmms-lab/LLaVA-Video-7B-Qwen2), the [VLM-3R LoRA](https://huggingface.co/Journey9ni/vlm-3r-llava-qwen2-lora), and the [CUT3R weights](https://drive.google.com/file/d/1Asz-ZB3FfpzZYwunhQvNPZEUA8XUNAYD/view).

The evaluator and checksums use the [original directory name](https://huggingface.co/lmms-lab/LLaVA-NeXT-Video-7B-Qwen2). Keep `NeXT` in the local path.

```bash
conda activate coverprune-vlm3r
huggingface-cli download lmms-lab/LLaVA-Video-7B-Qwen2 \
  --revision 013210b3aff822f1558b166d39c1046dd109520f \
  --local-dir data/models/LLaVA-NeXT-Video-7B-Qwen2
huggingface-cli download Journey9ni/vlm-3r-llava-qwen2-lora \
  --revision 173db47dc4784f4c4cd84ad7129a4ddbb4ef7113 \
  --local-dir data/models/vlm-3r-llava-qwen2-lora
```

For custom paths, set `--model-base` to the base checkpoint and `--model-path` to the LoRA directory containing `non_lora_trainables.bin`.

The [setup script](../scripts/setup_env.sh) builds the [CUT3R extension](https://github.com/Jian-Zhang-3DV/CUT3R/tree/51244364af3566d6473559f71a81b4accc75c424) used by [VLM-3R](https://github.com/VITA-Group/VLM-3R). Use the same `CUT3R_ROOT` as during setup (default `third_party/CUT3R`) and verify the weights before loading them.

```bash
gdown 1Asz-ZB3FfpzZYwunhQvNPZEUA8XUNAYD \
  -O "${CUT3R_ROOT:-third_party/CUT3R}/src/cut3r_512_dpt_4_64.pth"
checksums="$PWD/checksums"
(cd data && sha256sum -c "$checksums/llava_video.sha256" "$checksums/vlm3r_lora.sha256")
(cd "${CUT3R_ROOT:-third_party/CUT3R}" && sha256sum -c "$checksums/cut3r.sha256")
```

## Data Preparation

### Table 1 Annotations

Download [Scan2Cap](https://github.com/daveredrum/Scan2Cap) val (2,068 samples), [ScanQA](https://github.com/ATR-DBI/ScanQA) val (4,675), and [SQA3D](https://github.com/SilongYong/SQA3D) test (3,519) from [GS-Reasoner-Data](https://huggingface.co/datasets/ymccccc/GS-Reasoner-Data/tree/main/general_3d_tasks).

```bash
huggingface-cli download ymccccc/GS-Reasoner-Data --repo-type dataset \
  --revision 4ab6e5c45ac8d487504829fd0c1074ac290124ee \
  --include general_3d_tasks/scan2cap_val_llava_style.json \
            general_3d_tasks/scanqa_val_llava_style.json \
            general_3d_tasks/sqa3d_test_llava_style.json \
  --local-dir data/GS-Reasoner-Data
```

### Scene Frames

Table 1 uses `processed_data`. Tables 2 and 3 use `vggt_slam_processed_data`. Both sets include 47 of the same ScanNet scenes. Use [scenes.csv](../checksums/scenes.csv) to list the 382 unique scenes.

```bash
awk -F, 'NR > 1 {print $2}' checksums/scenes.csv | sort -u
```

If you need to export frames, request access from the dataset providers and download the validation scenes.

| Dataset | Scenes | Files |
| --- | --- | --- |
| [ScanNet](https://github.com/ScanNet/ScanNet) | 141 for Table 1, 88 for Tables 2 and 3 | Use the official script to download `scans/<scene>/<scene>.sens` and the corresponding `.txt` metadata. SQA3D test questions use ScanNet validation scenes. |
| [ScanNet++](https://kaldir.vc.in.tum.de/scannetpp/) | 50 for Tables 2 and 3 | Follow the [toolkit instructions](https://github.com/scannetpp/scannetpp) to download iPhone RGB videos, depth maps, COLMAP cameras and poses, and `splits/nvs_sem_val.txt`. |
| [ARKitScenes](https://github.com/apple-aiml-research/ARKitScenes) | 150 for Tables 2 and 3 | Use [`download_data.py`](https://github.com/apple-aiml-research/ARKitScenes/blob/main/DATA.md) to get `3dod/Validation` and `metadata.csv`. After extraction, each `3dod/Validation/<scene>/` should contain `<scene>_frames/`. |

In a separate [GS-Reasoner](https://github.com/WU-CVGL/GS-Reasoner) checkout, follow the [preprocessing instructions](https://github.com/WU-CVGL/GS-Reasoner/tree/main/scripts/3d/preprocessing) to export the validation frames. For ScanNet++ and ARKitScenes, add the ScanNet++ repository root and the ARKitScenes `threedod/benchmark_scripts` directory to `PYTHONPATH`.

Keep `--num_frames 10000 --image_size 480 640` and the original filenames. Link the exported directory to `data/processed_data` here or set `--output_dir` to `CoverPrune/data/processed_data/<dataset>` using an absolute path.

**Table 1** uses RGB, depth, intrinsics, and poses from `processed_data/scannet`. The reference data uses shared intrinsics and aligned poses. You can now [verify Table 1](#annotations-and-scenes).

### VGGT-SLAM Geometry

**Tables 2 and 3** use the exported RGB frames with [VGGT-SLAM geometry](https://huggingface.co/datasets/ymccccc/vggt_slam_processed_data). Download and verify all three archives.

```bash
huggingface-cli download ymccccc/vggt_slam_processed_data --repo-type dataset \
  --revision c6ddeeed4bdf023607722d01ea63131b24d885dc \
  --include arkitscenes.zip scannet.zip scannetpp.zip --local-dir data/vggt_slam_processed_data
(cd data && sha256sum -c ../checksums/vggt.sha256)
```

The archives contain geometry only. Extract them and link each dataset's `color` directory. The commands skip existing files and links.

```bash
for dataset in scannet scannetpp arkitscenes; do
  unzip -nq "data/vggt_slam_processed_data/$dataset.zip" -d data/vggt_slam_processed_data
  dest="data/vggt_slam_processed_data/$dataset/color"
  if [ ! -e "$dest" ] && [ ! -L "$dest" ]; then
    ln -s "../../processed_data/$dataset/color" "$dest"
  fi
done
```

The [frame sampler](../backends/scene.py) selects 32 frames per scene. For a shorter run, pass `--limit 1` to `evaluation.run`. Changing the frame count can select images without matching geometry.

The [video loader](../backends/video.py) matches files by scene and frame ID. A ScanNet frame has the following layout under `scannet/`.

```text
color/val/scene0011_00/000000.jpg
depth/val/scene0011_00/000000.png
pose/val/scene0011_00/000000.txt
intrinsic/val/intrinsic_depth_scene0011_00.txt
```

Depth is in millimeters. ScanNet++ and ARKitScenes use `intrinsics_<scene>.txt` for shared intrinsics. The loader also supports per-frame intrinsics in `intrinsic/val/<scene>/<stem>.txt` and applies `axis_align_matrix/val/<scene>_further_aligned_transform.txt` and `global_scale/val/<scene>.txt` when present.

### VSI-Bench Questions

Export the 5,130 [VSI-Bench](https://huggingface.co/datasets/nyu-visionx/VSI-Bench) test questions in ID order to match the [reference checksum](../checksums/vsibench.sha256). This command preserves the option order and leaves an existing file untouched.

```bash
mkdir -p data
python - <<'PY'
from datasets import load_dataset
from evaluation.verify_data import canonical_vsi

ds = load_dataset(
    "nyu-visionx/VSI-Bench", "full", split="test",
    revision="3a6a1cf9ac54c403509b15260897cc6ddc41b408",
)
content = canonical_vsi(ds)
with open("data/vsibench.json", "xb") as out:
    out.write(content)
PY
(cd data && sha256sum -c ../checksums/vsibench.sha256)
```

The evaluator reads `data/vsibench.json` or loads the test split from Hugging Face if the file is missing. Use `--vsi-file` for a local JSON array, JSONL, or Parquet file. Each record needs `id`, `dataset`, `scene_name`, `question_type`, `question`, and `ground_truth`. Multiple-choice questions also need an `options` list.

## Verification

The [checksums](../checksums/) identify our reference inputs. The original paper logs do not record all input hashes for each run.

### Annotations and Scenes

These checks run locally without a GPU, weights, or archives. Missing files and checksum mismatches return a nonzero exit code.

```bash
python -m evaluation.verify_data                                      # Annotations only
python -m evaluation.verify_data --task scan2cap scanqa sqa3d --scenes # Table 1
python -m evaluation.verify_data --task vsibench --scenes              # Tables 2 and 3
python -m evaluation.verify_data --scenes                              # All tables
python -m evaluation.verify_data --task vsibench --vsi-file /path/to/test.jsonl
```

| Reference | What the verifier checks |
| --- | --- |
| [table1.sha256](../checksums/table1.sha256) | The exact bytes of the three annotation files, including whitespace. |
| [vsibench.sha256](../checksums/vsibench.sha256) | The seven fields above, sorted by ID. The verifier warns if the questions are out of order. |
| [scenes.csv](../checksums/scenes.csv) | Separate RGB and geometry checksums for 141 Table 1 scenes and 288 scenes shared by Tables 2 and 3. |

`--scenes` uses the same 32-frame sampler as evaluation. It checks 13,728 frames across both directories. Add `--workers 1` to reduce concurrent reads.

- If `rgb` differs, check the frame list and image encoding.
- If `geometry` differs, check the data directory, depth maps, poses, intrinsics, alignment, and scale.

For each group, the verifier hashes a sorted `sha256sum` listing of unique files. Paths are relative to `processed_data` or `vggt_slam_processed_data` and preserve symbolic link names.

### Files and Checkpoints

Run the checks for the files you downloaded. Each should report `OK`. These checks compare exact bytes, including the order of VSI-Bench questions.

```bash
checksums="$PWD/checksums"
root="${DATA_ROOT:-data}"
(cd "$root" && sha256sum -c "$checksums/table1.sha256")
(cd "$root" && sha256sum -c "$checksums/vsibench.sha256")
(cd "$root" && sha256sum -c "$checksums/vggt.sha256")
(cd "$root" && sha256sum -c "$checksums/gs_reasoner.sha256")
(cd "$root" && sha256sum -c "$checksums/llava_video.sha256")
(cd "$root" && sha256sum -c "$checksums/vlm3r_lora.sha256")
(cd "${CUT3R_ROOT:-third_party/CUT3R}" && sha256sum -c "$checksums/cut3r.sha256")
```

## Quick Check

Run one example in the corresponding Conda environment to check model loading, pruning, generation, and scoring.

```bash
# Table 1
python -m evaluation.run --task sqa3d --limit 1 --frames 2 --max-new-tokens 32 \
  --output outputs/quickstart --resume

# Table 2
python -m evaluation.run --task vsibench --limit 1 --frames 2 \
  --output outputs/quickstart-vsi --resume

# Table 3
python -m evaluation.run --backend vlm3r --task vsibench --limit 1 --frames 2 \
  --output outputs/quickstart-vlm3r --resume
```

With two frames and 10% retention, `predictions.jsonl` should report `tokens=392`, `kept=40`, and `newlines=28`. See [Evaluation](../README.md#evaluation) for the full runs.

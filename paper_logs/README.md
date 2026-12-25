# Paper Results

This directory contains 24 original evaluation logs for CoverPrune and CoverPrune-Lite. Click a score to view the unrounded metrics and sample count. The CSV files include the Vanilla baselines cited in the [paper](https://arxiv.org/pdf/2608.13226#page=12).

## Table 1 (GS-Reasoner)

[All Table 1 metrics](table1/paper.csv)

| Method | Tokens kept | Scan2Cap CIDEr | ScanQA EM | SQA3D EM |
| --- | ---: | ---: | ---: | ---: |
| CoverPrune | 20% | [99.35](table1/scan2cap/coverprune-0.2.json) | [29.54](table1/scanqa/coverprune-0.2.json) | [59.70](table1/sqa3d/coverprune-0.2.json) |
| CoverPrune-Lite | 20% | [98.22](table1/scan2cap/coverprune_lite-0.2.json) | [29.41](table1/scanqa/coverprune_lite-0.2.json) | [58.37](table1/sqa3d/coverprune_lite-0.2.json) |
| CoverPrune | 10% | [93.84](table1/scan2cap/coverprune-0.1.json) | [28.64](table1/scanqa/coverprune-0.1.json) | [58.37](table1/sqa3d/coverprune-0.1.json) |
| CoverPrune-Lite | 10% | [93.71](table1/scan2cap/coverprune_lite-0.1.json) | [28.19](table1/scanqa/coverprune_lite-0.1.json) | [58.00](table1/sqa3d/coverprune_lite-0.1.json) |

We multiply ScanQA exact match (EM) by 100. SQA3D already reports EM as a percentage.

To reproduce `Acc.%`, round each metric to two decimals, divide by its Vanilla score, and average the ratios as a percentage. The [evaluator](../evaluation/metrics.py) uses full precision, which can change the result by 0.01 percentage points.

## Tables 2 and 3 (VSI-Bench)

[All Table 2 metrics](table2/paper.csv) · [All Table 3 metrics](table3/paper.csv)

| Table | Model | Tokens kept | CoverPrune | CoverPrune-Lite |
| --- | --- | ---: | ---: | ---: |
| 2 | GS-Reasoner | 20% | [59.76](table2/vsibench/coverprune-0.2.json) | [59.43](table2/vsibench/coverprune_lite-0.2.json) |
| 2 | GS-Reasoner | 15% | [58.27](table2/vsibench/coverprune-0.15.json) | [57.72](table2/vsibench/coverprune_lite-0.15.json) |
| 2 | GS-Reasoner | 10% | [56.83](table2/vsibench/coverprune-0.1.json) | [56.94](table2/vsibench/coverprune_lite-0.1.json) |
| 2 | GS-Reasoner | 5% | [52.66](table2/vsibench/coverprune-0.05.json) | [52.88](table2/vsibench/coverprune_lite-0.05.json) |
| 3 | VLM-3R | 10% | [54.69](table3/vsibench/coverprune-0.1.json) | [54.74](table3/vsibench/coverprune_lite-0.1.json) |
| 3 | VLM-3R | 5% | [51.28](table3/vsibench/coverprune-0.05.json) | [51.56](table3/vsibench/coverprune_lite-0.05.json) |

Each score is the average across eight tasks on 5,130 test questions. The logs include the task scores, model and generation settings, seeds, and Git revision.

## Verification

From the repository root, use Python 3.9 or later to verify the log hashes, sample counts, and all 160 reported values for both methods. The check runs offline using only the standard library.

```bash
python paper_logs/verify.py
```

[sources.csv](sources.csv) lists the original paths and SHA-256 checksums for the source and archived logs. We kept the files for Tables 1 and 2 unchanged. For Table 3, we replaced the local `gs_3d_data_folder` path with `<DATA_ROOT>/vggt_slam_processed_data`.

If you have the original experiment directories alongside this repository, you can also verify the source files.

```bash
python paper_logs/verify.py --source-root ..
```

The CSV files follow Tables 1–3 on pages 12–14 of the paper. The reference PDF has SHA-256 `c09bd64c429001375695156e7f63a7578fa842a893960c3fd7730c94710c71d5`.

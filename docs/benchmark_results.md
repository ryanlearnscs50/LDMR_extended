# Detection benchmarks

All scores are percentages measured in project runs. In the class tables, select a project score to open its run record. In the six-dataset tables, one checkpoint supplies the whole row. Each project record contains the measured values, evaluation command, checkpoint location and SHA-256 digest. A dash marks an empty cell.

## Table 1. Class-incremental detection at mAP@0.25

Scores cover all seen classes at the final stage. SUN RGB-D uses 40 classes and ScanNetV2 uses 35. The joint baseline trains on all classes together and is displayed once per dataset. The SUN RGB-D UniDet3D S5 pseudo-labeling and scene-replay runs use repaired cuboids. The UniDet3D fine-tuning, S3 pseudo-labeling, S3 scene-replay and joint baselines use the earlier SUN annotations.

| Backbone | Method | SUN RGB-D S3 | SUN RGB-D S5 | ScanNetV2 S3 | ScanNetV2 S5 |
| --- | --- | --- | --- | --- | --- |
| UniDet3D | Fine-tuning | [1.68](results/benchmarks/unidet3d-sunrgbd-s3-fine-tuning.json) | [0.67](results/benchmarks/unidet3d-sunrgbd-s5-fine-tuning.json) | [12.77](results/benchmarks/unidet3d-scannet-s3-fine-tuning.json) | [6.78](results/benchmarks/unidet3d-scannet-s5-fine-tuning.json) |
| UniDet3D | Pseudo labeling | [14.95](results/benchmarks/unidet3d-sunrgbd-s3-pseudo-labeling.json) | [10.72](results/benchmarks/unidet3d-sunrgbd-s5-pseudo-labeling.json) | [40.57](results/benchmarks/unidet3d-scannet-s3-pseudo-labeling.json) | [36.09](results/benchmarks/unidet3d-scannet-s5-pseudo-labeling.json) |
| UniDet3D | LDMR (object replay) | [16.27](results/benchmarks/unidet3d-sunrgbd-s3-ldmr.json) | — | [44.45](results/benchmarks/unidet3d-scannet-s3-ldmr.json) | — |
| UniDet3D | LDMR (scene replay) | [16.34](results/benchmarks/unidet3d-sunrgbd-s3-ldmr-scene.json) | [11.79](results/benchmarks/unidet3d-sunrgbd-s5-ldmr.json) | [40.58](results/benchmarks/unidet3d-scannet-s3-ldmr-scene.json) | [38.82](results/benchmarks/unidet3d-scannet-s5-ldmr.json) |
| UniDet3D | Joint Training | [22.81](results/benchmarks/unidet3d-sunrgbd-joint.json) | — | [44.81](results/benchmarks/unidet3d-scannet-joint.json) | — |
| TR3D | Fine-tuning | [5.05](results/benchmarks/tr3d-sunrgbd-s3-fine-tuning.json) | [3.37](results/benchmarks/tr3d-sunrgbd-s5-fine-tuning.json) | [12.64](results/benchmarks/tr3d-scannet-s3-fine-tuning.json) | [7.04](results/benchmarks/tr3d-scannet-s5-fine-tuning.json) |
| TR3D | Pseudo labeling | [26.92](results/benchmarks/tr3d-sunrgbd-s3-pseudo-labeling.json) | [23.89](results/benchmarks/tr3d-sunrgbd-s5-pseudo-labeling.json) | [33.48](results/benchmarks/tr3d-scannet-s3-pseudo-labeling.json) | [20.10](results/benchmarks/tr3d-scannet-s5-pseudo-labeling.json) |
| TR3D | LDMR (object replay) | [27.78](results/benchmarks/tr3d-sunrgbd-s3-ldmr.json) | [21.63](results/benchmarks/tr3d-sunrgbd-s5-ldmr.json) | [35.86](results/benchmarks/tr3d-scannet-s3-ldmr.json) | — |
| TR3D | LDMR (scene replay) | [27.97](results/benchmarks/tr3d-sunrgbd-s3-ldmr-scene.json) | [23.90](results/benchmarks/tr3d-sunrgbd-s5-ldmr-october.json) | [38.11](results/benchmarks/tr3d-scannet-s3-ldmr-scene.json) | [26.56](results/benchmarks/tr3d-scannet-s5-ldmr.json) |

## Table 2. Dataset-incremental detection at mAP@0.25

The column order is the training order for incremental runs. Each dataset is evaluated after stage six. Joint training uses all six datasets together. Avg gives each dataset equal weight and is calculated before rounding. Fixed-vocabulary runs use the native dataset evaluators. Growing-vocabulary and joint runs average two passes on local native ground truth. Differences across these protocols include changes in evaluation as well as training.

| Backbone | Method | Result record | ScanNet | ARKitScenes | S3DIS | MultiScan | 3RScan | ScanNet++ | Avg |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| UniDet3D | Fine-tuning (fixed vocabulary) | [Checkpoint & command](results/benchmarks/six-domain-unidet3d-fine-tuning.json) | 23.87 | 5.62 | 39.24 | 41.68 | 31.61 | 23.47 | 27.58 |
| UniDet3D | Pseudo labeling (fixed vocabulary) | [Checkpoint & command](results/benchmarks/six-domain-unidet3d-pseudo-labeling.json) | 26.54 | 9.88 | 41.69 | 48.49 | 38.25 | 21.39 | 31.04 |
| UniDet3D | LDMR (growing vocabulary) | [Checkpoint & command](results/benchmarks/six-domain-unidet3d-ldmr.json) | 56.69 | 39.26 | 50.89 | 51.97 | 47.63 | 23.27 | 44.95 |
| UniDet3D | Joint Training | [Checkpoint & command](results/benchmarks/six-domain-unidet3d-joint.json) | 72.91 | 58.68 | 62.47 | 61.42 | 64.51 | 23.52 | 57.25 |
| TR3D | Fine-tuning (fixed vocabulary) | [Checkpoint & command](results/benchmarks/six-domain-tr3d-fine-tuning.json) | 30.75 | 4.05 | 44.23 | 42.70 | 33.75 | 23.46 | 29.82 |
| TR3D | Pseudo labeling (growing vocabulary) | [Checkpoint & command](results/benchmarks/six-domain-tr3d-pseudo-labeling.json) | 42.57 | 15.21 | 51.35 | 57.22 | 43.77 | 25.35 | 39.25 |
| TR3D | LDMR (growing vocabulary) | [Checkpoint & command](results/benchmarks/six-domain-tr3d-ldmr.json) | 58.26 | 50.94 | 58.41 | 54.56 | 54.11 | 23.63 | 49.98 |
| TR3D | Joint Training | [Checkpoint & command](results/benchmarks/six-domain-tr3d-joint.json) | 73.16 | 61.14 | 64.01 | 64.03 | 66.08 | 26.06 | 59.08 |

## Table 3. Class-incremental detection at mAP@0.50

| Backbone | Method | SUN RGB-D S3 | SUN RGB-D S5 | ScanNetV2 S3 | ScanNetV2 S5 |
| --- | --- | --- | --- | --- | --- |
| UniDet3D | Fine-tuning | [0.63](results/benchmarks/unidet3d-sunrgbd-s3-fine-tuning.json) | [0.29](results/benchmarks/unidet3d-sunrgbd-s5-fine-tuning.json) | [10.43](results/benchmarks/unidet3d-scannet-s3-fine-tuning.json) | [5.24](results/benchmarks/unidet3d-scannet-s5-fine-tuning.json) |
| UniDet3D | Pseudo labeling | [7.72](results/benchmarks/unidet3d-sunrgbd-s3-pseudo-labeling.json) | [4.90](results/benchmarks/unidet3d-sunrgbd-s5-pseudo-labeling.json) | [25.04](results/benchmarks/unidet3d-scannet-s3-pseudo-labeling.json) | [21.64](results/benchmarks/unidet3d-scannet-s5-pseudo-labeling.json) |
| UniDet3D | LDMR (object replay) | [8.55](results/benchmarks/unidet3d-sunrgbd-s3-ldmr.json) | — | [28.77](results/benchmarks/unidet3d-scannet-s3-ldmr.json) | — |
| UniDet3D | LDMR (scene replay) | [8.42](results/benchmarks/unidet3d-sunrgbd-s3-ldmr-scene.json) | [5.38](results/benchmarks/unidet3d-sunrgbd-s5-ldmr.json) | [25.69](results/benchmarks/unidet3d-scannet-s3-ldmr-scene.json) | [24.94](results/benchmarks/unidet3d-scannet-s5-ldmr.json) |
| UniDet3D | Joint Training | [13.66](results/benchmarks/unidet3d-sunrgbd-joint.json) | — | [30.13](results/benchmarks/unidet3d-scannet-joint.json) | — |
| TR3D | Fine-tuning | [2.39](results/benchmarks/tr3d-sunrgbd-s3-fine-tuning.json) | [1.04](results/benchmarks/tr3d-sunrgbd-s5-fine-tuning.json) | [10.42](results/benchmarks/tr3d-scannet-s3-fine-tuning.json) | [5.55](results/benchmarks/tr3d-scannet-s5-fine-tuning.json) |
| TR3D | Pseudo labeling | [16.44](results/benchmarks/tr3d-sunrgbd-s3-pseudo-labeling.json) | [13.58](results/benchmarks/tr3d-sunrgbd-s5-pseudo-labeling.json) | [13.83](results/benchmarks/tr3d-scannet-s3-pseudo-labeling.json) | [10.64](results/benchmarks/tr3d-scannet-s5-pseudo-labeling.json) |
| TR3D | LDMR (object replay) | [17.64](results/benchmarks/tr3d-sunrgbd-s3-ldmr.json) | [12.89](results/benchmarks/tr3d-sunrgbd-s5-ldmr.json) | [14.92](results/benchmarks/tr3d-scannet-s3-ldmr.json) | — |
| TR3D | LDMR (scene replay) | [17.30](results/benchmarks/tr3d-sunrgbd-s3-ldmr-scene.json) | [14.11](results/benchmarks/tr3d-sunrgbd-s5-ldmr-october.json) | [16.07](results/benchmarks/tr3d-scannet-s3-ldmr-scene.json) | [11.89](results/benchmarks/tr3d-scannet-s5-ldmr.json) |

## Table 4. Dataset-incremental detection at mAP@0.50

The evaluation order and averaging match Table 2.

| Backbone | Method | Result record | ScanNet | ARKitScenes | S3DIS | MultiScan | 3RScan | ScanNet++ | Avg |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| UniDet3D | Fine-tuning (fixed vocabulary) | [Checkpoint & command](results/benchmarks/six-domain-unidet3d-fine-tuning.json) | 14.90 | 0.95 | 29.31 | 32.18 | 18.57 | 14.74 | 18.44 |
| UniDet3D | Pseudo labeling (fixed vocabulary) | [Checkpoint & command](results/benchmarks/six-domain-unidet3d-pseudo-labeling.json) | 14.94 | 1.19 | 30.69 | 33.89 | 24.88 | 12.80 | 19.73 |
| UniDet3D | LDMR (growing vocabulary) | [Checkpoint & command](results/benchmarks/six-domain-unidet3d-ldmr.json) | 38.22 | 27.05 | 34.12 | 37.91 | 29.96 | 15.68 | 30.49 |
| UniDet3D | Joint Training | [Checkpoint & command](results/benchmarks/six-domain-unidet3d-joint.json) | 59.12 | 45.86 | 47.80 | 47.88 | 47.14 | 16.53 | 44.06 |
| TR3D | Fine-tuning (fixed vocabulary) | [Checkpoint & command](results/benchmarks/six-domain-tr3d-fine-tuning.json) | 19.28 | 1.03 | 34.53 | 31.68 | 21.54 | 13.06 | 20.19 |
| TR3D | Pseudo labeling (growing vocabulary) | [Checkpoint & command](results/benchmarks/six-domain-tr3d-pseudo-labeling.json) | 30.63 | 7.14 | 37.62 | 44.23 | 33.68 | 15.82 | 28.19 |
| TR3D | LDMR (growing vocabulary) | [Checkpoint & command](results/benchmarks/six-domain-tr3d-ldmr.json) | 40.52 | 38.79 | 40.49 | 43.65 | 41.75 | 16.03 | 36.87 |
| TR3D | Joint Training | [Checkpoint & command](results/benchmarks/six-domain-tr3d-joint.json) | 55.36 | 50.30 | 44.45 | 48.25 | 54.07 | 17.26 | 44.95 |

## Evaluate a project checkpoint

Use the Bash functions and environments in the [handoff evaluation setup](researcher_handoff.md#evaluation-setup). Set `RUN` to the record’s `workspace_directory` under your shared experiment root (`WORKSPACE`), and `OUT` to a fresh absolute output path. Run the command in the record’s `evaluate` field. Weights and path-dependent inputs live in the shared workspace. The result records and their scores at the precision retained by the evaluator are included in this repository. The measurement field distinguishes final training validation from standalone checkpoint evaluation. The command starts a fresh evaluation, whose point sampling can differ from training validation. UniDet3D SUN RGB-D S3 object replay uses the final training validation because the standalone evaluation exhausted GPU memory.

This example evaluates the TR3D SUN RGB-D S3 object-replay checkpoint using its stored validation index.

```bash
RUN="$WORKSPACE/checkpoints/LDMR_extended/tr3d-sunrgbd-s3-ldmr"
OUT="$WORKSPACE/tr3d-sunrgbd-s3-ldmr-eval"
legacy tools/eval_incremental.py configs/memory/sunrgbd_s3_tr3d_obj.py "$RUN/checkpoint.pth" --eval mAP --seed 200 --metrics-out "$OUT.json" --cfg-options "data.val.data_root=$RUN/data" "data.val.ann_file=$RUN/val.pkl"
```

For six-domain commands that use `ROOTS` or `EXPORTS`, set them to the six-domain roots and native export JSON files from [data preparation](dataset_incremental.md#data). On the shared machine these are `$WORKSPACE/week6_runs/dataset_roots.json` and `$WORKSPACE/week6_runs/native_exports.json`.

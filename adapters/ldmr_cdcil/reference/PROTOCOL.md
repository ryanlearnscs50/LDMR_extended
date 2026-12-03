# Protocol: cross-domain class-incremental 3D indoor detection, Order 1

This file specifies the experiment independently of the detector, so that a
port to another codebase (e.g. TR3D) produces numbers comparable to ours.
Everything here is what the code in this repository does; file references
point at the implementation.

## 1. Setting in one paragraph

One detector meets six indoor 3D datasets **one after another**. At stage k it
trains only on dataset k's training split, starting from the stage k−1
weights; the earlier datasets' data are not available. Each dataset brings its
own class list, so the label space grows: the detector must detect every class
seen so far, in scenes from every dataset seen so far, without being told at
test time which dataset a scene comes from. The reported number is one pooled
mAP over all six validation sets after the last stage.

## 2. Datasets, order, data per stage

Order 1 (the canonical order, `incremental/class_manifest.json`):

| stage | dataset | train scenes | samples per epoch | iterations per epoch (2 GPUs × 4) | epochs | val scenes |
|---|---|---|---|---|---|---|
| 1 | ScanNet | 1201 | 1201 (all) | 151 | 512 (shipped checkpoint) | 312 |
| 2 | ARKitScenes | 4493 | 359 (0.08) | 45 | 256 | 549 |
| 3 | S3DIS (train Areas 1, 2, 3, 4, 6; val Area 5) | 204 | 65 (0.33 per area) | 9 | 160 | 68 |
| 4 | MultiScan | 174 | 43 (0.25) | 6 | 160 | 42 |
| 5 | 3RScan | 385 | 57 (0.15) | 8 | 96 | 47 |
| 6 | ScanNet++ | 230 | 75 (0.33) | 10 | 160 | 50 |

- **Samples per epoch.** UniDet3D's datasets take a `partition` fraction
  (`unidet3d/s3dis_dataset.py:60-106`, same in the other dataset classes): an
  epoch is `int(partition × N)` samples, each drawn uniformly at random with
  replacement from all N training scenes. Every scene can be seen; an "epoch"
  is just short. These fractions are the upstream joint-training config's and
  are kept unchanged. Iterations per epoch are as logged by our runs: the
  distributed sampler splits the samples over the 2 GPUs and rounds up. A port
  should match **optimizer steps per stage** (epochs × iterations per epoch),
  not epochs: stage 2 is 256 × 45 = 11,520 steps, stage 6 is 160 × 10 = 1,600.
- **Epoch budgets** (`incremental/eopt_schedule.json`) were fixed once by the
  rule "earliest validation epoch reaching max(0.98 × final, final − 0.015) of
  a 256-epoch run, median over donor runs, rounded up to 32, floor 96, cap
  256". They are part of the protocol now; do not re-tune them per method.
- Total validation population: **1068 scenes**.
- Preprocessed data: the UniDet3D authors' Hugging Face release
  (`maksimko123/UniDet3D`), one folder per dataset under `data/`; formats in
  `data/*/README.md` of upstream UniDet3D.

## 3. Label space

- **Unified vocabulary** = the sorted set-union of the six datasets' class-name
  strings, exact string match (`unidet3d/encoder.py:151-152`): 99 classes.
  Names that mean the same object but are spelled differently (`trash can` /
  `trash_can`, `tv` / `tv_monitor`, `bookcase` / `bookshelf`) are **separate
  classes**. This is inherited from upstream and is part of the protocol.
- **Revealed classes after stage k**, `C_k` = union of the class lists of
  datasets 1..k, sorted. Sizes 18 / 26 / 28 / 33 / 33 / 99; new classes per
  stage 18 / 8 / 2 / 5 / 0 / 66. Stage 5 (3RScan) brings no new class.
  The full table is `protocol/stage_classes.csv` (per stage: class, index in
  the stage vocabulary, new/old, whether this dataset annotates it).
- **All-labels rule.** At stage k every annotated instance of dataset k is
  supervised, including instances of classes revealed at an earlier stage.
  Labels are mapped from the dataset's own class list into indices of
  `sorted(C_k)` by name (`incremental/transforms.py`, `RemapToRevealedClasses`).
- **Classification head.** One shared head over `sorted(C_k)` plus a
  `no_obj` row: 19 → 27 → 29 → 34 → 34 → 100 rows. At a stage transition,
  rows are copied by class name and rows of new classes are freshly
  initialised (`incremental/head_surgery.py`). At stage k the current
  dataset's queries are classified over all of `C_k`; earlier classes that
  dataset k does not annotate therefore receive only background-negative
  gradient. (Upstream UniDet3D would instead restrict each dataset to its own
  columns; we deliberately do not, because the test protocol below has no
  dataset identity.)

## 4. Training recipe (stages 2–6)

- **Initialisation**: all weights from the end of stage k−1 (the last epoch's
  checkpoint, not the best one), head grown as above. Optimizer and LR
  schedule restart at every stage.
- **Optimizer**: AdamW, lr 2e-4, weight decay 0.05, gradient clipping max-norm
  10. **LR schedule**: PolyLR, power 0.9, from 0 to the stage's last epoch.
- **Batch**: 8 scenes in total (2 GPUs × 4). Validation and checkpoint every
  32 epochs (monitoring only).
- **Augmentation / pipelines**: each dataset's own train pipeline from the
  upstream joint config, unchanged.
- **Seeds**: `randomness.seed` = 0, 1, 2 for the three reference runs. The
  fresh head rows use seed 0 in every run.
- **Stage 1**: UniDet3D trained on ScanNet alone for 512 epochs from the
  OneFormer3D ScanNet backbone weights, same optimizer, batch 8; our network
  scored ScanNet mAP@0.25 0.7639 on its own vocabulary (its training config
  is `checkpoints/stage1_scannet_B1L_config.py`). All reference runs share
  this one network. A new run, or a TR3D port, trains its own stage-1
  ScanNet network; report its ScanNet mAP beside the incremental numbers.

## 5. What a method may and may not use

- May: the current dataset's training data; any earlier checkpoint (e.g. as a
  teacher); anything computed from the current data with earlier models
  (pseudo labels).
- Not in the default setting: stored scenes, features or statistics from an
  earlier dataset (replay / exemplar memory), and any extra data. A method
  that uses them is a different setting and must say so beside its number
  (the paper's tables carry an "extra need" column for this).
- **At test time**: one model, loaded from one checkpoint (enforced by
  `incremental/eval_guard.py`); one vocabulary for every scene; no dataset
  label. The one place our evaluation uses the scene's dataset is the box
  parametrisation of the box head (rotated boxes for ARKitScenes, axis-aligned
  elsewhere), which follows the dataset's annotation format.

## 6. Evaluation

**Reported number** (`incremental/eval_stage.py --task-id-mode unified
--geometry uniform --pooled`, `incremental/metric.py`, `IndoorMetricPooled`):

1. The stage-6 checkpoint predicts boxes for all 1068 validation scenes, every
   scene scored over the 99-class vocabulary.
2. Post-processing is the same for every dataset ("uniform geometry"): no
   superpoint-based box trimming, fast NMS, NMS IoU 0.5.
3. Ground-truth labels are mapped by name into the 99-class vocabulary.
4. All scenes go into **one** `indoor_eval` call (the upstream ScanNet-style
   evaluator: per-class detections ranked by score across all scenes, matched
   to ground truth at 3D IoU ≥ t; rotated IoU for ARKitScenes scenes,
   axis-aligned elsewhere).
5. **mAP@t = (1/|K|) Σ_{c ∈ K} AP_c(t)**, K = classes with at least one
   ground-truth box in the pooled validation set (96 of 99 at stage 6;
   `file folder`, `rack`, `stapler` have none). t ∈ {0.25, 0.50}.
6. The test pipelines of five datasets subsample points at random, so the
   score of one checkpoint varies between passes. The reported number is the
   mean of **2 passes**.

Headline: **pooled mAP@0.25** (key `pooled/mAP_0.25`, identical to
`pooled/macro_mAP_0.25`). Also reported: pooled mAP@0.50 and the
GT-count-weighted class mean `micro` (Σ n_c AP_c / Σ n_c), which puts 77 % of
its weight on the 18 stage-1 classes and is a retention diagnostic, not mAP.
Of the macro weight, 65.6 % sits on the 66 classes revealed at stage 6.

**Scoring a port**: write per-scene predictions in the neutral format
(`protocol/FORMAT.md`) and run `protocol/score.py` against
`protocol/gt_val_stage6.pkl`. It runs the same metric code on the same
ground truth.

**Per-stage monitoring** (not the reported number;
`incremental/results/<run>/stage_k.json`): after each stage, every seen
dataset scored with its own class list (dataset identity given), plus unseen
datasets on the classes revealed so far. Useful for forgetting curves.

## 7. Reference numbers (sequential fine-tuning, this code, Order 1)

Pooled metric at stage 6, mean of 2 passes per run; ± is the sample standard
deviation over runs. Source: our results ledger, comparability class
`P3b.25.S1.L` (pooled, uniform geometry, all-labels, Order 1, stage-1 network
`B1L`), and the per-run files in `reference_results/`.

| row | mAP@0.25 | micro@0.25 | mAP@0.50 | micro@0.50 | n |
|---|---|---|---|---|---|
| stage-1 network, no further training (floor) | 0.0756 | 0.2852 | 0.0533 | 0.2204 | 1 |
| **sequential fine-tuning** (this repository) | **0.0956 ± 0.0037** | 0.2389 ± 0.0057 | 0.0586 ± 0.0024 | 0.1532 ± 0.0004 | 3 |
| joint training on all six datasets (ceiling; different class `P3b.25.JOINT`) | 0.2398 ± 0.0058 | 0.5671 ± 0.0018 | 0.1731 ± 0.0046 | 0.4410 ± 0.0005 | 2 |

Per run: seed 0 **0.0920**, seed 1 **0.0955**, seed 2 **0.0994** mAP@0.25.

- Fine-tuning beats the floor on mAP@0.25 (+0.0200) because it learns the
  later classes, and loses to it on micro (−0.0463) because it forgets the
  ScanNet classes: the two metrics move in opposite directions under
  forgetting, which is why both are reported.
- **Noise.** Run-to-run sd of fine-tuning: 0.0037 mAP@0.25 (n = 3); the
  chain-to-chain sd our ledger uses for this class is 0.0045. With that, the
  smallest difference resolvable between two methods at n = 3 runs each is
  about 2 × 0.0045 × √(2/3) ≈ 0.0073 mAP@0.25. A single run is a direction,
  not a result.
- **Scoring noise is of the same size.** Six single passes over the *same*
  seed-0 checkpoint (29 October 2026: the reference file's 2, a re-run of
  `eval_stage`'s 2, the exporter's 2) gave 0.0935, 0.0906, 0.0916, 0.0994,
  0.0930, 0.0885 mAP@0.25: sd 0.0037 per pass, so about 0.0026 for a 2-pass
  mean. The cause is random point subsampling in the test pipelines of every
  dataset except ScanNet (ScanNet's score was 0.3293 in every pass). Rescoring
  a checkpoint therefore does not reproduce its number; if two methods are
  close, score each with more passes (`--passes 4`) and say so.
- Per-dataset stage-6 numbers (unified vocabulary, per dataset) are in each
  `reference_results/seed*/pooled_stage_6.json` under `mean`.


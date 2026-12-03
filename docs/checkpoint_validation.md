# Checkpoint validation against reported baselines

Validation date: 2026-10-13. These are full-validation-set checkpoint
reevaluations through the maintained LDMR/TR3D implementation. They test loading,
inference, label conventions and evaluation. They do not reproduce training or
establish equality of different memory methods.

## Completed checks

All values below are mAP@0.25 percentages. Deltas are percentage points.

| Checkpoint and evaluation protocol | Reported | Measured | Delta |
|---|---:|---:|---:|
| LDMR SUN RGB-D-40, S3 final | 29.12 | 29.3648 | +0.2448 |
| LDMR SUN RGB-D-40, S5 final | 25.10 | 25.0266 | -0.0734 |
| LDMR SUN RGB-D-40, S10 final | 19.38 | 19.3716 | -0.0084 |
| LDMR ScanNet-35, S5 final | 27.46 | 27.4577 | -0.0023 |
| LDMR SUN RGB-D S5, stage 1, eight seen classes | 53.61 | 53.5182 | -0.0918 |
| TR3D SUN RGB-D-10, standard supervised checkpoint | 67.1 best; 66.3 median | 65.9190 | -1.1810 vs best; -0.3810 vs median |

LDMR references: [repository results](https://github.com/qianpeisheng/LDMR#results)
and [S5 stage manifest](https://huggingface.co/Peisheng/LDMR/blob/main/sunrgbd_5stage/manifest.json).
TR3D reference: [OpenMMLab maintained project](https://github.com/open-mmlab/mmdetection3d/tree/main/projects/TR3D#results-and-models).
The [machine-readable records](results/checkpoint_validation.json) include exact
metrics, checkpoint/config/log hashes and local artifact locations. These six
runs use evaluation seed 0. Small observed differences do not define a general
correctness tolerance or a statistical confidence interval.

LDMR SUN RGB-D uses all 5,050 validation scenes and the original project
40-class metadata. ScanNet uses all 312 validation scenes, the original 35
classes and frequency order, and a derived copy of local metadata with the
documented +1 correction from zero-based to raw NYU40 box labels. No source
data was changed. This legacy ScanNet evaluation needs points, not meshes or
superpoints, so it does not depend on the UniDet3D preprocessing workaround.

TR3D uses the checkpoint's ten classes and readable original `label_v1`
annotations on all 5,050 validation scenes. The existing 50,000-point exports
are retained; the exact random preprocessing sample used by the authors is
unavailable. The published best and median aggregate five training runs followed
by five test runs. The current single-checkpoint result is below both reported
figures and is not an exact reproduction. Evaluation seeds 0/1/2 give
65.9190%, 65.8979%, and 65.8628% respectively (mean 65.8932%). This narrow
test-seed range does not explain the full gap to the published median. It also
cannot measure training variability. All three results are retained.

## Issues found and corrected

The standalone SUN RGB-D evaluator previously assigned `seen_classes_for_eval`
but the plain dataset ignored it. Early-stage metrics therefore included future
classes despite a seen-class console message. The dataset now filters GT and
predictions and uses the actual seen-class denominator. A numerical regression
distinguishes 100% AP for the only seen class from 50% when a missed future class
is included. Full-final-stage behavior remains unchanged. The eight-class real
checkpoint check above validates the repaired path. Use `--eval-class-scope all`
only when an explicitly all-class historical curve is intended.

Training-split evaluation now unwraps `RepeatDataset`, evaluates the underlying
annotations once, and preserves the dataset family. It no longer supplies a
ScanNet-only option to SUN RGB-D. Six protocol configuration tests cover this
selection path; no new full training-split AP claim follows from them.

Published OpenMMLab TR3D checkpoints use `conv_reg`/`conv_cls` names and a
bias-free classifier. The maintained head uses `bbox_conv`/`cls_conv` and a bias.
`tools/convert_tr3d_checkpoint.py` explicitly renames the known tensors, adds
an exact zero classifier bias, checks class order, and requires strict complete
model compatibility. Tests verify identical classifier/regression outputs and
reject missing, mismatched or nonfinite weights. Every one of the 262 converted
model tensors from the maintained CLI matches the checkpoint used above.

## Reproduction interfaces

From the legacy environment and repository root:

```bash
python tools/eval_incremental.py \
  configs/incremental/sunrgbd/tr3d_dynamic_head_8x5_pseudo_memory_ld_design2_reviewing_52211.py \
  /path/to/released/sunrgbd_5stage/stage_05.pth \
  --eval mAP --seed 0 --metrics-out /path/to/new/evaluation.json

python tools/convert_tr3d_checkpoint.py \
  configs/tr3d/tr3d_sunrgbd-3d-10class.py \
  /path/to/published/tr3d_checkpoint.pth /path/to/new/converted.pth
```

The standard `tools/test.py` also accepts `--metrics-out`. Supply an evaluation
config with the correct original annotation version and ordered classes.
Reports include the actual class scope, scene count, seed, input hashes, source
config text and resolved config representation. A report is published only after
finite scalar metrics are available, and an existing report is never overwritten.
Keep the source and environment alongside the report; hashes cannot restore files.

The separate host evaluator is documented in the
[UniDet3D adapter guide](../adapters/ldmr_unidet3d/README.md#evaluating-a-saved-host-checkpoint).
It passed a seven-scene real-data check with all 35 classes using a saved
five-stage integration checkpoint. This verifies the evaluation command; that
lightly trained checkpoint is not a competitive detector baseline. Host metrics
retain their dataset nesting and explicitly identify undefined AP values.

## Training and TR3D_OBJ comparison boundaries

Detached jobs use an archived source snapshot: original LDMR SUN RGB-D S5,
seed 200, from scratch; and the maintained 25%-dose object+pseudo S5 extension,
seed 201, continuing stages 2–5 from the released stage-1 checkpoint. The latter
has a historical local reference of 24.612%. The object continuation finished
with exit 0: final mAP@0.25 **23.102%**, mAP@0.50 **13.024%**, on 5,050
validation scenes. This is **1.510 percentage points below** its historical
reference, so accuracy reproduction remains unverified. Original LDMR training
has now completed: final logged mAP@0.25 **24.747%**, mAP@0.50 **14.201%**.
All five final epoch-5 checkpoints contain finite model/optimizer tensors, all
679 archived source files match, and stage metrics cover every seen class with
consistent per-class means. These are saved training-validation results, not a
fresh checkpoint reevaluation. Audit: `week5_audit/continuation_20261013_2255/ldmr_checkpoints.json`. The two runs have different initializations and method settings
and are not a matched ablation.

The completed object's five checkpoints (including the released stage 1) contain
finite tensors; all five banks reload with 160/320/480/640/800 objects. Final
metrics cover all 40 classes and agree with the mean of per-class AP within
serialization rounding. All 679 archived source hashes match. The historical
run has the same resolved base configuration and selected scene/object identities
at every stage. A further comparison of all 2,400 stored crop entries across
the five banks found exact agreement in point arrays, boxes, sizes, yaw, source
floor offsets, coordinate frames and effective replay weights. These checks do
not explain the accuracy gap. Historical source
was dirty and not fully archived, and numerical training reproducibility is not
established. Neither an implementation regression nor numerical variation has
been isolated as the cause. Local audit: `week5_audit/object_continuation_audit_20261013.json`.
The associated regression run passed 371 tests (16 dependency warnings).
No additional training was launched for this audit. Crop comparison evidence:
`week5_audit/object_crop_comparison_20261013.json`.

[TR3D_OBJ's report](https://github.com/qianpeisheng/TR3D_OBJ/blob/main/OBJBANK_PLAN.md)
lists S5 pseudo-only 25.03%, object+pseudo 18.33%, and object+masking 19.10%.
Those use distinct budgets, insertion/crop and loss semantics. No matching
released checkpoint was located in the inspected documentation/snapshot, so
those values are contextual references, not reevaluated results or numerical
targets for this extension. A faithful reproduction needs its matching artifacts
or a separately specified run of that exact implementation.
## Related correctness investigation

See the [prediction and accuracy-divergence audit](correctness_investigation.md)
for the measured SUN pseudo-label divergence and inference variability, the
UniDet3D output repairs, and full ScanNet target-geometry verification. These
findings supplement the checkpoint results above without changing historical
metrics or establishing training-accuracy reproduction.

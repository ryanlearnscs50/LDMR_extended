# Prediction validity and accuracy-divergence investigation

**Validation correction (October 14):** Earlier host stage-transfer claims are
withdrawn. Stage expansion lost sparse-layer version metadata, and the loader
skipped incompatible backbone tensors while continuing training. Saved-file
comparisons did not check the loaded model. This affects the historical host
multi-stage and paired-pseudo evidence below; metrics remain recorded observations,
but do not validate correct incremental weight transfer. The maintained code now
preserves module metadata and checks every loaded tensor before training. See
[checkpoint-loading correction](results/unidet3d_checkpoint_loading.json).

The October 13 audit found and repaired two prediction defects in the UniDet3D
adapter and a checkpoint-selection defect in the legacy trainer. These repairs
do not establish detector accuracy parity. Detailed local evidence is retained
under `week5_audit/anomaly_investigation/` at the workspace root; the portable
summary is [correctness investigation evidence](results/correctness_investigation.json).

## Corrected behavior

UniDet3D superpoint trimming can return infinite or NaN box coordinates when a
query contains no points, or a zero-volume box for planar/single-point support.
The adapter now removes these unsupported detections while preserving valid
boxes, labels and scores. Nonfinite decoder outputs raise an explicit error;
they are not silently discarded as unsupported geometry. Prediction also
restores caller-owned superpoint masks, including when inference raises, because
upstream inference adds batch offsets in place.

The saved full-data object stage-5 checkpoint produced 90,009 predictions over
312 validation scenes before the repair, including seven nonfinite boxes.
After support filtering it produces 90,002 valid predictions. mAP@0.25 changes
from 0.003154923329 to 0.003154926436, effectively unchanged. The invalid boxes
were a real output defect, but do not explain the low accuracy.

Legacy pseudo-label generation now prefers the preceding stage's `latest.pth`,
with the highest numbered `epoch_N.pth` as a fallback. Previously it preferred
`epoch_1.pth`, which selected an early teacher whenever several epochs were
retained. Numeric ordering, copied/symlinked latest checkpoints, missing aliases
and absent checkpoints are covered. Existing SUN comparison artifacts show that
both runs used their final stage-2/3 checkpoints, so this defect is not the cause
of their accuracy difference. Archived running experiments remain unchanged.

## ScanNet geometry and short-schedule accuracy

An independent audit reconstructed aligned bounding boxes from the raw semantic
and instance masks for all 1,201 training and 312 validation scenes. All 27,886
objects matched a same-class saved annotation within 1e-3 coordinate tolerance;
the maximum coordinate error was 7.08e-7. Every object had positive box dimensions
and at least one majority-support superpoint. This rules out missing superpoint
targets and point-mask/annotation geometry disagreement for these source records.
It does not validate every augmentation or establish learning quality.

The original ScanNet-35 protocol is unchanged. The host run used random
initialization, batch size 1 and one epoch per stage. The pinned upstream config
uses a pretrained initialization, batch size 8 and 1,024 epochs; the short run
is an execution check rather than a reproduction of that accuracy schedule.
The first seven classes fall from 7.6176% mAP@0.25 after stage 1 to 0.0005053%
after stage 5. Strong forgetting and weak final-stage learning remain measurable
limitations. Neither the geometry audit nor the prediction repair establishes
a single causal explanation or a ranking of memory methods.

## SUN RGB-D divergence

The historical/current dose25+pseudo runs reach 0.24612/0.23102 final mAP@0.25.
Previous audits found identical selected object identities and crop payloads.
The first observed difference is already present in stage-2 pseudo labels,
before either continuation trains: 3,585 versus 3,584 detections. Scene 8218
contains the differing detection, whose historical confidence was 0.5000128,
just above the 0.5 cutoff. Small score differences can therefore change discrete
training targets. Later stages also use different learned teachers and labels.

A focused probe of the released stage-1 checkpoint on that scene found non-bitwise
outputs on all five repeats with an identical hashed point tensor. Fresh point
sampling additionally changed the number of detections above 0.5 from three to
two. The pseudo generator's existing `seed` parameter controls scene subsampling;
it does not independently seed inference point sampling. These are demonstrated
sources of variation, not a controlled attribution of the final 1.51 percentage
point gap. Historical dirty source was not fully archived. Array-index box
differences are not geometric displacement estimates when detection ordering
changes.

The legacy detector constructs MinkowskiEngine sparse tensors without specifying
quantization mode, selecting its default `RANDOM_SUBSAMPLE`. A separate fixed-input
probe reproduced different selected features in 657–732 of 41,827 voxels across
nine repeated constructions, while the voxel coordinates stayed identical. This
isolates a source of nondeterministic input features before the backbone; it is
stronger evidence than attributing all differences to generic floating-point noise.
The original voxelization rule is preserved for protocol continuity. This probe
does not quantify its causal contribution to the final trained-model gap.
Resetting Python, NumPy, Torch and CUDA seeds to 201 before every construction
still changes 648–715 voxel feature rows in the repeated control, so ordinary
seed resetting alone does not eliminate this observed variability.

The historical final checkpoint was also reevaluated on all 5,050 validation
scenes with the maintained evaluator: mAP@0.25 is 0.24579859 versus its saved
0.24612 (a -0.03214 percentage point difference), and mAP@0.50 is 0.13888621.
The much larger gap to the newly trained 0.23102 checkpoint therefore remains
a training-reproduction concern; this single reevaluation is not a statistical
bound on evaluation variability.

## Follow-up validation: matcher, training inputs and replay

The host matcher now selects up to `topk` supported queries with stable tie
breaking by query index. The pinned upstream matcher requested `topk + 1`
queries even in smaller scenes (a reproduced crash), and its strict cost
threshold could discard every positive when costs tied. Distinct-cost assignments
match upstream in the regression fixture. The adapter config selects the repaired
matcher for new runs; frozen full-data runs still use their archived source.
This changes tied/small-scene training behavior and must be recorded in comparisons.

The follow-up also found that upstream training offsets caller-owned superpoint
IDs and replaces box/query targets. Training now owns deep copies of its samples,
preserving the caller's supervision even if loss computation raises. MMEngine's
`BaseDataElement.clone()` shares nested data fields in the installed version;
the first attempted repair using that method failed the new regression and was
replaced with `deepcopy`. Input point tensors and gradient computation are retained.

A previously completed fixed-scene learning diagnostic fit all 25 objects across
seven classes in `scene0024_00`: training-scene AP25/AP50 rose from zero to 1.0
after 200 updates, with finite losses. It used the repaired matcher, fixed
unaugmented inputs, and fresh sample copies. This demonstrates fitting capability
for that sample, not validation accuracy, matcher ablation, or a cause of the
full-data accuracy gap. The probe's source hashes were checked and source copies
retained before the subsequent training-input repair.

An existing seeded pass through all 331 stage-5 training scenes produced 323
successful object insertions; every supervised object had superpoint support.
Old natural objects remain deliberately unsupervised in this no-pseudo baseline.
This measures replay exposure without changing supervision or the saved run.
Separately, replay-only historical/current comparisons across 100 carriers in
each of stages 2–5 found identical output arrays and final RNG states, with
17/20/21/19 successful insertions. That narrows the SUN investigation but does
not reconstruct the full historical training environment.

Local evidence is under `week5_audit/validity_followup/`. Existing archived
experiment sources remain intact: 679 legacy and 678 host file hashes match.

Final follow-up verification: **377 legacy tests passed**, plus **24 configuration
tests** after adding the matcher-wiring assertion; **35 isolated host tests
passed with no skips**, including real CUDA forward/backward, batch input
preservation, prediction, and spawned workers. Dependency warnings remain.
The before-fix failures and intermediate test failures are retained alongside
the successful logs and source hashes in `validity_followup/verification.json`.

## Paired matcher learning diagnostic

A subsequent controlled diagnostic ran original and repaired matchers for 200
updates each on the same fixed `scene0024_00` sample. Initial model weights,
point bytes, instance masks and labels had identical hashes across branches.
Both branches used the maintained input-ownership and prediction repairs.
Both reached training-scene AP25/AP50 of 1.0 with finite losses. Within each
branch, both matchers were evaluated on the exact same tensors at every loss
call: all 1,400 calls per branch returned identical assignments (189,000
assignments per matcher per branch). Therefore this scene did not exercise the
repaired tie/small-query behavior, and its fitting result cannot explain the
full-data low accuracy through a matcher effect. Intermediate AP trajectories
differed despite matching initialization and assignments; this is not an
accuracy benefit attributable to the repair.

This is one training scene and seed, not held-out accuracy or evidence that the
matcher defects never affect other scenes. The existing tie/small-query
regressions remain relevant. Reports, exact source copies and the comparison
script are retained in `week5_audit/validity_followup/matcher_learning_evidence/`
and its parent directory. The portable JSON includes the paired observations
and input/source identities. No production implementation changed in this pass;
the prior 377 legacy/35 host test results remain the latest suites.

## Repaired-source full-data validation in progress

At October 13, approximately 17:24 SGT, a separate detached GPU1 queue is running
all five original ScanNet-35 stages with the maintained repairs: object, scene,
then no memory. Full splits remain 1,201 training and 312 validation scenes;
seed200, one epoch/stage, batch1, scene budget120 and object budget20/class.
All three modes have now completed with passing source/input/checkpoint, bank
and validation-result audits. Final AP25: object 0.182147%, scene 0.645189%,
none 0.046746%. See the [completed-run report](unidet3d_validation.md#completed-repaired-source-full-split-runs).
This short schedule checks execution and produces qualified measurements; it
cannot establish published-schedule accuracy parity or full LDMR method support.

Source and upstream Python/config files are copied into
`week5_audit/repaired_full_host_20261013/`, with hashes, environment inventories,
commands and detached supervisor status. Source integrity is checked around
children. Each mode must pass checkpoint/input integrity, learned-weight transfer,
bank/replay reload, finite training/metrics, class coverage and full validation
scene-count audits before the next mode starts. The result auditor was checked
against all five completed older object stages, and its scene replay comparator
against all five existing full-data banks and four replay exports. These are
auditor checks, not results of the new training. Existing older-source queues
remain unchanged and must be reported separately.

## Verification boundaries

The original investigation passed 377 legacy tests and 18 isolated host tests,
including CUDA gradients/predictions and spawned data-loader workers,
with no skips. A targeted support-trimming regression failed before the repair.
Host checks now assert finite positive-volume predictions, preserved input masks,
empty output when all boxes lack support, and rejection of nonfinite decoder
outputs. Dependency warnings remain. Finite testing is not a zero-defect claim.

Full host pseudo-label/learning-dynamics/reviewing parity, exact within-stage
resume, distributed validation and matched multi-seed accuracy remain outside
the verified baseline. Original LDMR and both older/repaired host queues have now completed and passed
their stated completion audits. Original LDMR final logged AP25 is 24.747%.
These checks close the execution-status uncertainty, not the accuracy or
full-method gates. Completion evidence: `week5_audit/continuation_20261013_2255/`.

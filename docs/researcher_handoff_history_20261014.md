# Researcher handoff: memory banks and UniDet3D adapter

**Validation correction (October 14):** Earlier host stage-transfer claims are
withdrawn. Stage expansion lost sparse-layer version metadata, and the loader
skipped incompatible backbone tensors while continuing training. Saved-file
comparisons did not check the loaded model. This affects the historical host
multi-stage and paired-pseudo evidence below; metrics remain recorded observations,
but do not validate correct incremental weight transfer. The maintained code now
preserves module metadata and checks every loaded tensor before training. See
[checkpoint-loading correction](results/unidet3d_checkpoint_loading.json).

This maintained checkout provides scene and object replay in LDMR/TR3D and a
random-replay baseline port to UniDet3D. Use the support boundaries below when
choosing an experiment. The UniDet3D port includes an experimental frozen-teacher pseudo-label route,
but does not implement the complete LDMR learning-dynamics and reviewing method.

## Start here

| Task | Entry point and reference |
|---|---|
| Install LDMR and select scene/object/no memory | [Memory-bank guide](memory_banks.md), `tools/train_incremental.py` |
| Understand selectors, budgets, state formats and resume limits | [Memory-bank guide](memory_banks.md) |
| Interpret historical accuracy and measured efficiency | [Methods and results](memory_methods_and_results.md) |
| Check current inference against released baselines | [Checkpoint validation](checkpoint_validation.md) |
| Review prediction repairs and unexplained accuracy results | [Correctness investigation](correctness_investigation.md) |
| Install the separate UniDet3D runtime | [Runtime setup](../adapters/environment/README.md) |
| Prepare ScanNet metadata, export banks, run host stages | [Adapter guide](../adapters/ldmr_unidet3d/README.md) |
| Review host integration evidence and remaining evaluation gates | [Validation report](unidet3d_validation.md) |
| Understand source pins and architectural choices | [Port assessment](unidet3d_port.md), [reference decisions](../adapters/ldmr_unidet3d/REFERENCE_DECISIONS.md) |

Maintain one repository with two isolated Python environments. LDMR vendors an
older MMDetection3D; UniDet3D uses the newer installed package. Do not put the
LDMR repository root on the host interpreter's `PYTHONPATH`. The sequence
supervisor selects the correct environment for each child command. Retain the
pinned UniDet3D checkout separately; it is a dependency, not a second copy of
the maintained memory implementation.

## Verified scope

| Component | Evidence | Boundary |
|---|---|---|
| LDMR scene/object banks | Population, replay, selection, state validation and round-trip regression tests; historical banks loaded | Bank restoration does not restore all optimizer/RNG/review lifecycle state |
| Population efficiency | Cached and uncached selections/crops agree; bounded source-cloud cache and removal-payload checks | Component I/O/retention measurements are not end-to-end detector speedups |
| UniDet3D random scene/object/no-memory modes | Registered pipelines, CUDA finite-gradient/prediction tests and fresh-process CLI construction | Default random baseline; optional box/pseudo route below; optional S5 scene Design-2 selection; opt-in online S5 scene reviewing implemented; object Design-2 selection is implemented as a ScanNet adaptation; online object reviewing is implemented with persistent-worker draw receipts and bank-weight handoff; five-stage small-data acceptance passed |
| UniDet3D original ScanNet-35 S5 sequence | Three modes × five stages on full 1,201-train/312-val split; 15 finite saved checkpoints and genuine superpoints; historical runtime transfer claims withdrawn | One epoch/stage, random initialization, one seed; execution validation with low accuracy, not a method ranking |
| LD measurement and trajectory APIs | Shared legacy matching; strict planned-step/coverage/GT/policy validation; reference Design-2 scoring and sealed snapshots | Standalone collector verified on a repaired six-scene before/after trajectory; epoch-boundary capture and original S5 scene selector now wired through the sequence; online S5 scene reviewing implemented; object Design-2 now connects carrier measurements to the existing object ranker; five-stage small-data acceptance passed |
| Original class protocol | Original mapping unchanged; S3/S5/S10 definitions checked | Full scene-count coverage is separate from class fidelity; S3/S10 lack full real-data sequence checks |

The historical method scores and the new implementation checks answer different
questions. The small host runs cannot rank replay methods. See the
[machine-readable evidence](results/unidet3d_integration.json) for their exact
scope and the [historical evidence](results/memory_evidence.json) for earlier
detector results. Evidence describes the source state at each recorded run;
later changes require relevant regression checks, not retrospective claims
that the old training used new code.

## Validation workflow

From the repository root, use the legacy environment:

```bash
OMP_NUM_THREADS=2 UNIDET3D_ROOT=/path/to/UniDet3D \
  /path/to/ldmr/bin/python -m pytest tests -q
```

Set `UNIDET3D_ROOT` to your pinned upstream checkout. If omitted, the legacy
configuration fixture uses `../reference/UniDet3D` relative to the repository;
a missing config fails with a setup message rather than skipping coverage.
Host tests use `UNIDET3D_ROOT` explicitly; run them outside the legacy root:

```bash
cd /tmp
OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=0 \
  PYTHONPATH=/path/to/repo/adapters:/path/to/UniDet3D \
  UNIDET3D_ROOT=/path/to/UniDet3D \
  /path/to/host/bin/python -m pytest \
  /path/to/repo/adapters/tests -q
```

Check the test summary for CUDA skips. Passing only CPU helpers does not verify
native sparse convolutions, gradients or detector inference. For a new data
source, follow genuine-superpoint preparation and bounded sequence commands in
the adapter guide before a long experiment. Launch long training detached and
retain its console log. Dataset files remain read-only.

Run the host suite separately from `repo/tests`: collecting both in one pytest
process can put the legacy `mmdet3d` package on the host import path, even when
the initial working directory is `/tmp`.

After a sequence completes, audit its saved state with the host interpreter:

```bash
cd /tmp
/path/to/host/bin/python /path/to/repo/adapters/tools/audit_checkpoints.py \
  /path/to/completed_sequence --output /path/to/new_audit.json \
  --require-source-match
```

The audit requires all requested stages and commands to have completed, checks
finite saved model/optimizer state and the final epoch, and verifies transfer of
all learned weights and classifier rows at each transition. It rejects existing
output files. It does not evaluate accuracy, inspect banks or prove the complete
host model schema; use the standalone evaluator and bank checks for those.
Without `--require-source-match`, later source edits are recorded separately from
artifact validity. A source mismatch must not be interpreted as source-verified
reproduction. Keep the original archived source available.

Stage expansion and standalone evaluation reject malformed protocol metadata,
nonfinite tensors and dtype mismatches. Evaluation reports preserve missing-class
NaN metrics as explicit null values and named paths; infinite metrics are errors.

Both host training entry points reject train/validation scene-ID overlap and
shared point files, including symlinks and hard links with different scene IDs.
Independent copies with renamed IDs are not detected: preserve original scene
identities when converting data. The standalone stage command requires a new
work directory for training and uses exclusive creation to prevent overwrites;
`--validate-only` constructs datasets/model without writing training output.
Point validation requires complete float32 XYZRGB rows and exactly one int64
entry per point for every mask.

## Extending or comparing methods

Object replay preserves the input box container's axis-aligned/yaw semantics
when merging crops. This matters for ScanNet: later rotations must enlarge
axis-aligned boxes to enclose the rotated geometry. A regression reproduces the
previous loss of `with_yaw=False` and checks the corrected augmentation path.
This fix does not explain the separate SUN RGB-D continuation accuracy gap.

Keep class maps, annotation visibility and geometry contracts explicit. Test a
new selector through population and replay, including budget overflow, empty
classes and restored-bank continuation. For new host transforms, verify all
point masks remain aligned after insertion and sampling, then check finite
gradients and predictions in the host runtime. Do not infer instance identity
from a filtered detection-box row.

For comparisons, preserve the same split, supervision, initialization, stage
schedule and evaluator. Report scene entries, object crops, points, bytes and
replay exposure separately; equal entry counts are not equal storage or compute.
Stage transitions copy learned weights and class-name-mapped classifier rows
but deliberately reset the optimizer. The host sequence supervisor supports
verified stage-boundary continuation into a new directory; see
[continuation guide](../adapters/ldmr_unidet3d/README.md#continuing-after-a-completed-stage).
Completed source/data/settings/artifact identities must match, and inherited
stage directories must remain available. Exact within-stage resume is not
implemented.

New POSIX sequence launches own their child process groups. SIGTERM or Ctrl-C
stops the active command and its workers before the supervisor records failure,
with a five-second grace period before forced termination. This allows the
existing verified completed-stage continuation path after an orderly stop.
SIGKILL, machine failure, and older frozen snapshots retain the limitations
described in the continuation guide.

Archive the maintained source (including uncommitted additions), pinned upstream
revision, environment versions, protocol, input provenance, resolved configs,
commands, logs, checkpoints and bank artifacts with each research run. A hash
manifest identifies files but cannot reconstruct them. Load pickle/checkpoint
artifacts only from trusted sources.

## Remaining work

The latest October 13 continuation passed 377 legacy tests and 35 separately run
host tests (no skips), including CUDA and two spawned data-loader workers. Real
stage-boundary recovery passes for all three modes; initialized weights match
direct continuation, while final training tensors are not bitwise reproducible.
See [recovery evidence and limits](unidet3d_validation.md#stage-boundary-recovery-and-worker-validation).
The earlier artifact auditor also passed all 15 saved five-stage model/optimizer
checkpoints and 12 learned-weight transfers. The
original source paths now differ in five files, which the audit records; these
checks do not retroactively validate training with the latest source. Local
source/log hashes and audit reports are consolidated in
`week5_audit/continuation_verification.json` at the workspace root. Dependency
warnings remain, and finite test coverage is not a zero-defect guarantee.

Full original ScanNet data is now ready: official genuine superpoints were
joined after exact point-row and file-hash verification for all 1,201 train and
312 validation scenes. Original 35-class labels and splits are preserved; see
the [data recovery evidence](unidet3d_validation.md#full-scannet-data-recovery).
The full-data object sequence has completed all five stages with finite
checkpoints, exact stage transfers and validated replay banks. Its final
mAP@0.25 is only 0.3155% on the one-epoch-per-stage execution schedule; detector
quality and method comparisons remain unverified. The older no-memory/scene sequences and all three subsequent repaired-source
sequences have now completed and passed their artifact audits. Repaired final
AP25 is 0.046746% / 0.645189% / 0.182147% for none / scene / object.
See the [completed-run report](unidet3d_validation.md#completed-repaired-source-full-split-runs)
for all stage scores and the limits on comparisons.

The subsequent [correctness investigation](correctness_investigation.md) repairs
invalid trimmed predictions, prediction mask mutation and early-teacher checkpoint
selection. Full-source geometry matches across all 1,513 scenes. The prediction
repair leaves the low host AP essentially unchanged; SUN pseudo-label divergence
and inference variability are measured, but the final training gap remains open.
The follow-up also verifies the bounded host matcher, fixes training sample
mutation, and records a completed single-scene fitting diagnostic. That diagnostic
is not validation accuracy. A later paired matcher diagnostic used identical
initial weights and input bytes: both branches fit the scene, and assignments
agreed on all 2,800 calls across the two trajectories. It does not explain the
full-data accuracy gap. Final follow-up hashes and logs are under
`week5_audit/validity_followup/verification.json`; prior evidence stays intact.

Full UniDet3D pseudo-label/LD/reviewing extensions, exact training resume,
distributed multi-GPU validation, matched multi-seed accuracy comparisons and a
fresh-machine installation trial remain outside the verified baseline. The
current handoff is suitable for continuing development with these boundaries;
it is not a certification that every research configuration is error-free.


## Auditing validation results

After the checkpoint audit above, run this runtime-independent strict metric
check (the validation count must match your own dataset split):

```bash
python3 /path/to/repo/adapters/tools/audit_metrics.py /path/to/completed_sequence \
  --validation-scenes 312 --output /path/to/new_metrics_audit.json
```

It checks every epoch in the current host configuration (validation each epoch),
all seen-class AP and recall values, their means, scene counts, and finite scalar
history. It supports inherited stage directories and hashes the inspected logs.
Missing-class/undefined metrics fail this strict audit; the standalone evaluator
still preserves undefined AP as null for inspecting partial datasets. Existing
reports are never overwritten. This complements checkpoint and bank audits;
passing it does not establish accuracy parity or prove dataset identity.

Latest audit-tool continuation: **389 legacy tests passed**, 16 dependency
warnings. The 35-test native host result above is prior evidence; detector and
training implementations were unchanged in this continuation.


## Portability check and installation blocker

An October 13 relocated-checkout trial copied maintained sources and upstream to
independent directories. With explicit `UNIDET3D_ROOT`, **389 legacy tests** and
**35 CUDA host tests** passed (16/219 warnings, no host skips). Import origins
confirmed that tests used the relocated code and kept the two MMDetection3D
runtimes separate. All 820 copied-file hashes remained unchanged. This validates
source-layout portability using existing environments, not a fresh installation.
Local evidence: `week5_audit/portability_20261013/summary.json`.

The host environment passes `pip check`. The legacy environment does not:

| Installed metadata requirement | Working environment / finding |
|---|---|
| MMDetection3D NumPy 1.21.5 | NumPy 1.23.5 |
| MMDetection3D Numba 0.53.0 | Numba 0.56.4 |
| MMDetection3D NetworkX <2.3 | NetworkX 2.8.8 |
| OpenCV 5.0.0.93 requires NumPy >=2 on Python 3.9 | NumPy 1.23.5; import and basic resize work, declared compatibility does not |
| nuscenes-devkit requires Jupyter | Not installed; notebook tooling is not exercised by the tested detector paths |

These conflicts are an installation/release blocker despite passing runtime
checks. The October 14 [validated isolated installation profile](legacy_install.md) updates the
stale pins passed in a fresh isolated environment (389 tests and native CUDA checks). The table above
describes the preserved working environment, not the newly validated isolated environment.
Do not change that environment until the new native and regression gates pass.
The source-specific OpenCV check is only a basic operation, not comprehensive
image-library validation. Exact interrupted-stage resume, distributed training,
full host LDMR-method support and matched accuracy validation also remain open.


### October 14 parity and installation continuation

All 119 tracked Python files under the legacy model and class-mapping trees are
byte-identical to original LDMR revision
`ab67f3d7a3e6e98c6f66182832bb37e8656cceaa`. A focused protocol, teacher checkpoint
and pseudo-convention suite passed 39 tests. Evidence is in
`week5_audit/install_20261014/reference_parity.json` and `parity_tests.log`.
This verifies source preservation and tested contracts, not full method accuracy.

The [host method parity contract](../adapters/ldmr_unidet3d/METHOD_PARITY.md)
records the unfinished pseudo/LD/reviewing gates. In particular, host mask-derived
boxes cannot silently replace teacher box geometry. Full host method parity and
matched accuracy remain open while the isolated legacy install trial runs.

The synthetic explicit-box loss probe passes in all three memory modes. It
verifies geometry/labels at the criterion, finite CUDA losses/gradients, and
query-support invariance to corrupted loss-input masks. It is not a full pseudo
pipeline or a preprocessing leakage test. With these three new regression cases,
the full host suite passes **38 tests**, no skips, 227 dependency warnings,
89.89 seconds. Evidence: `week5_audit/host_box_contract_20261014/summary.json`.

### October 14 installation acceptance

The isolated legacy installation completed successfully: dependency metadata,
sparse CUDA forward/backward, MMCV NMS, OpenCV and config serialization all pass;
389 legacy tests pass with 16 dependency warnings and no skips. All archived
source hashes and downloaded wheel hashes were rechecked. The maintained checker
also passes from outside the checkout. See [installation guide](legacy_install.md)
and [machine-readable evidence](results/legacy_install.json). Portable resolved
constraints are included. Existing working environments remain untouched; a
fresh-machine installation remains untested.

### October 14 pseudo-supervision continuation

The opt-in single-stage host box/pseudo path passes **415 legacy tests and 53
host tests**, with no skips (16/263 dependency warnings). Teacher preprocessing
ignores hidden annotations and missing mask paths; joint flip/rotation/scale and
finite CUDA supervision checks pass across all three synthetic memory modes.
A real no-memory S2 smoke run passes on eight training scenes and two validation
scenes: 102 accepted teacher boxes preserve geometry/labels at the criterion,
1,784 gradient checks pass, and model/optimizer checkpoint tensors are finite.
See [usage and limits](../adapters/ldmr_unidet3d/README.md#experimental-pseudo-supervision)
and [evidence](results/unidet3d_pseudo.json). The real smoke uses a mask-trained
teacher and a partial validation split, so it establishes no accuracy comparison.
The sequence supervisor remains a random baseline; full pseudo sequences, real
scene/object pseudo training, host LD/reviewing and matched accuracy remain open.


### Online scene reviewing acceptance

Opt-in S5 scene reviewing now runs during host training and retains sealed
measurement history through final Design-2 selection. A fresh five-stage run
and a five-epoch persistent-worker stage-2 run passed original-policy and
runtime-transfer audits. Optimizer state continues across review boundaries.
See [reviewing evidence](results/unidet3d_scene_reviewing_integration.json) and
[usage](../adapters/ldmr_unidet3d/README.md#online-scene-reviewing). Tiny-data
weight increases rounded to zero extra visits; the persistent-worker DataLoader
fixture separately verifies weighted extra visits. Object method integration,
matched full-data accuracy and broader reliability gates remain open.


### Object Design-2 acceptance

The ScanNet object path now connects captured host trajectories to the existing
object ranker and next-stage crop replay. Five real small-data stages passed
independent selector, carrier coverage, runtime transfer and capture audits.
All 582 legacy and 59 CUDA host tests passed. This adapts the ScanNet F1/.25,
lambda .3 policy, not the older SUN object recall/.50 configuration. Online
object reviewing, corrected matched full-data accuracy and broader reliability
checks remain open. See [evidence](results/unidet3d_object_design2_integration.json)
and [usage](../adapters/ldmr_unidet3d/README.md#object-design-2-training-and-selection).


### Online object reviewing acceptance

Online ScanNet object reviewing now updates persistent-worker crop draws from
source-seat LD-drop weights, retains sealed observations, and preserves the last
consumed weights through bank/crop export into the next stage. Natural scene
sampling and the training runner/optimizer/scheduler remain continuous.

A five-stage sequence plus a five-epoch persistent-worker trial passed eight
review comparisons and fifteen epoch receipts: 113 actual crop draws, 108 accepted
placements, six draws with boosted weights. Five bank selections, persisted
weights, four loaded transfers and nine captured checkpoint pairs passed audits.
All 584 legacy and 62 CUDA host tests passed. The first sequence trial was stopped
to correct weight persistence and is excluded from acceptance.
See [evidence](results/unidet3d_object_reviewing_integration.json) and
[usage](../adapters/ldmr_unidet3d/README.md#online-object-reviewing).

Next is corrected full-stage, matched-seed accuracy validation, followed by exact
within-stage resume, distributed behavior and fresh-machine installation checks.
These integration results do not establish detector accuracy or flawlessness.

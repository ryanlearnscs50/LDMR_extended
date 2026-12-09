# Reusable scene and object memory codebase

The [benchmark tables](benchmark_results.md) cover class- and dataset-incremental detection at mAP@0.25 and mAP@0.50. Each score links to a record, or shares its row’s record in the six-dataset tables. Each record gives the evaluation command, workspace checkpoint path and SHA-256 digest. The class tables identify scene and object replay separately. The dataset tables identify the vocabulary used for each incremental run.

This implementation supports LDMR scene replay and a TR3D_OBJ-style object-memory
extension in one maintained codebase. The TR3D runtime and UniDet3D runtime use
separate environments and share memory-bank policies and the original class maps.

Start with the [method guide](reference_methods.md), which defines the four
detector/memory paths, named recipes, training exposure and explicit adaptations.
The [standalone verification](#standalone-verification) describes the current checks and their limits.

## Select a replay unit

Peisheng’s SUN40 TR3D_OBJ experiment follows the **TR3D class increments** row. Its classifier grows from 8 to 40 classes over five stages on one dataset. The six-domain growing-vocabulary rows below extend this idea to successive datasets. [Original configuration](https://github.com/qianpeisheng/TR3D_OBJ/blob/cd667a180c3cbf4eae29cf779ea907592400266f/configs/incremental/sunrgbd/tr3d_objbank_8x5_objbank_pseudo.py)

Original LDMR stores scenes. LDMR++ offers the TR3D_OBJ-style object recipe alongside it. Stage 1 builds the initial bank. Each subsequent replay stage consumes the preceding bank and publishes the next one. A training sample can contain zero pasted objects because insertion is probabilistic and collision checked.

| Incremental workflow | Original scene LDMR | LDMR++ object replay | Evaluate a checkpoint (either replay unit) |
|---|---|---| --- |
| TR3D class increments | `tools/train_incremental.py configs/memory/{dataset}_s{n}_ldmr.py` | Same launcher with `configs/memory/{dataset}_s{n}_tr3d_obj.py` | `legacy tools/eval_incremental.py "$CFG" "$CKPT" --eval mAP --seed "$SEED" --metrics-out "$OUT.json"` |
| UniDet3D class increments | `adapters/tools/run_sequence.py --memory-mode scene --recipe ldmr` | Same launcher with `--memory-mode object --recipe tr3d_obj` | `host "$SRC/adapters/tools/evaluate_stage.py" --config "$CFG" --checkpoint "$CKPT" --val-info "$VAL" --upstream-root "$UNIDET3D_ROOT" --seed "$SEED" --work-dir "$OUT"` |
| TR3D growing vocabulary | `python -m ldmr_cdcil.tr3d_sequence --method ldmr` | Same module with `--method tr3d_obj` | 1. `legacy -m ldmr_cdcil.tr3d_neutral --base configs/tr3d/tr3d_sunrgbd-3d-40class.py --exports "$EXPORTS" --upstream "$UNIDET3D_ROOT" --method "$METHOD" --checkpoint "$CKPT" --output "$OUT"`<br>2. `host -m ldmr_cdcil.tr3d_score --upstream "$UNIDET3D_ROOT" --receipt "$OUT/receipt.json" --output "$OUT/metrics.json"` |
| UniDet3D growing vocabulary | `python -m ldmr_cdcil.sequence --method ldmr --exports EXPORTS --legacy-python LEGACY` | Same module with `--method tr3d_obj --exports EXPORTS` | `host -m torch.distributed.run --standalone --nproc_per_node=1 --module ldmr_cdcil.evaluation --roots-json "$ROOTS" --upstream "$UNIDET3D_ROOT" --method "$METHOD" --checkpoint "$CKPT" --output "$OUT"` |

The table gives the selector for each launcher. For class increments, substitute `scannet` or `sunrgbd` for `{dataset}` and 3 or 5 for `{n}`. On UniDet3D pass the corresponding `--stage-setting` value from the following table.

| Dataset | S3 | S5 |
|---|---|---|
| ScanNet35 | `scannet35_s3_freqorder_15_10_10` | `scannet35_s5_freqorder` |
| SUN40 | `sunrgbd40_s3_20_10_10_freqorder` | `sunrgbd40_s5_freqorder` |

Use fresh work directories. For class increments supply the input paths and interpreter flags in the [named method commands](reference_methods.md#commands). For dataset increments, `EXPORTS` is a JSON map from each of the six domain names to its native training and validation export paths. Generate these with `adapters/tools/export_dataset_infos.py` in the modern environment. The [growing-vocabulary guide](cdcil_protocol.md) lists the root, interpreter and initialization arguments.

### Evaluation setup

From the repository root, set `SRC="$PWD"`. Set `LEGACY` and `HOST` to the absolute Python executable paths for the TR3D and UniDet3D environments, and `UNIDET3D_ROOT` to the pinned UniDet3D checkout. Define these Bash functions once. The host evaluator runs outside the source tree so it imports the modern MMDetection3D installation.

```bash
legacy() (
  cd "$SRC" || exit 1
  PYTHONPATH="$SRC:$SRC/adapters:$SRC/adapters/ldmr_cdcil/reference:$SRC/configs/_base_/class_mappings" "$LEGACY" "$@"
)
host() (
  cd /tmp || exit 1
  PYTHONPATH="$SRC/adapters:$SRC/adapters/ldmr_cdcil/reference:$UNIDET3D_ROOT" "$HOST" "$@"
)
```

For a published result, use its JSON record. Set `WORKSPACE` to the shared experiment root and `RUN="$WORKSPACE/<workspace_directory>"`, substituting the record’s directory. On the shared machine, `WORKSPACE=/data3/ryan/ldmr_exploration`. Check `sha256sum "$RUN/checkpoint.pth"` against `checkpoint.sha256`, then use the record’s `evaluate` command with a fresh `OUT`. The workspace also holds the validation indices and data referenced by those commands. The measurement field identifies whether the reported value came from training validation or a separate checkpoint evaluation.

For the generic commands above, use absolute paths for inputs and outputs. Set `CKPT` to the checkpoint being evaluated and `OUT` to a fresh output path under an existing directory. Commands writing `$OUT.json` create a file. The others create a work directory.

- **Class increments.** Set `SEED` to the evaluation seed. For TR3D, use the matching `configs/memory/` training recipe as `CFG` and point its validation dataset at your prepared data. For UniDet3D, use that stage’s `training/resolved_stage.py` as `CFG` and its validation manifest (`val.pkl`) as `VAL`.
- **Growing vocabulary.** Use the stage-6 checkpoint. Set `METHOD` to `ldmr` for scene replay or `tr3d_obj` for object replay. TR3D uses the run’s `EXPORTS` JSON and writes two prediction files before scoring them. UniDet3D uses the six-domain `ROOTS` JSON and runs both evaluation passes in one command.

Dataset object banks hold up to 100 crops per exact class name with at least 20 source points. The loader aligns ScanNet XYZ to its boxes and stores RGB on a common scale. Sampling chooses a class and an exemplar, then tests candidate placements against current targets and other insertions. The six-domain transfer preserves source orientation and uses the enclosing axis-aligned box for heads that require one. UniDet3D gives each pasted dataset crop a new superpoint. Growing-vocabulary S3DIS uses the points inside the stored crop as one instance target. This adapts box crops to mask supervision and can include background points inside the source box.

### Verify replay without training

From the standalone repository root, set `SRC="$PWD"`, `LEGACY` and `HOST` to absolute paths to the two Python executables, and `UNIDET3D_ROOT` to the prepared native UniDet3D checkout. Use a temporary directory on an executable filesystem for the fixture drivers. Run the following CPU fixtures.

```bash
export OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' TMPDIR=/tmp UNIDET3D_ROOT
PYTHONPATH="$SRC:$SRC/adapters:$SRC/adapters/ldmr_cdcil/reference:$SRC/configs/_base_/class_mappings" \
  "$LEGACY" -m pytest -q tests/test_tr3d_class_replay_matrix.py tests/test_tr3d_dataset_object_matrix.py tests/test_dataset_object_bank.py tests/test_unidet3d_stage_schedule.py

cd /tmp
export LDMR_LEGACY_PYTHON="$LEGACY"
export PYTHONPATH="$SRC/adapters:$SRC/adapters/ldmr_cdcil/reference:$UNIDET3D_ROOT"
"$HOST" -c 'import mmdet3d,pytest,sys; sys.exit(pytest.main(sys.argv[1:]))' -q \
  "$SRC/adapters/tests/test_cross_stage_replay.py" "$SRC/adapters/tests/test_dataset_object_pipeline.py" "$SRC/tests/test_cdcil_object_sequence.py"
```

The class fixtures load persisted banks and inspect later packed training samples on both class splits and datasets. The dataset fixtures exercise stages 2–6 in each vocabulary, with stage 1 as the empty-memory control. Controlled driver tests replace teacher inference and optimization with fixtures. The UniDet3D class scene fixture uses a small scene selection for replay testing. The standalone GPU checks below exercised actual teacher inference and bounded replay training. Historical scene-LDMR results retain their original memory unit.

## Setup and execution

1. Install the [legacy environment](legacy_install.md); install the separate
   [UniDet3D environment](../adapters/environment/README.md) for host experiments.
2. Prepare data following the [memory guide](memory_banks.md) and
   [adapter guide](../adapters/ldmr_unidet3d/README.md). Use the original
   SUN40/ScanNet35 label maps; host superpoints must align with every point row.
3. Run a named method from [reference_methods.md](reference_methods.md) into a
   new work directory. Archive the source, resolved configuration and environment.
4. Validate checkpoints, metrics, class coverage, bank provenance and reviewing
   receipts. Preserve all artifacts needed for completed-stage continuation.

## Standalone verification

On December 3, 2026, all **1,339 tests** passed in three fresh processes on the standalone checkout at `0714932d`. The legacy environment ran 973 tests, the modern environment ran 276 tests under `tests/`, and a separate modern process ran the 90 adapter tests, including worker-process and cross-runtime cases. All 123 test modules ran with zero skips.

The ScanNet regression exercises the public raw extraction and index preparation commands for train, validation and test inputs. A separate check against the historical ScanNet train and validation indices converted all 48,706 boxes to one-based NYU40 labels. Reprocessing those labels preserved every ID.

Run the complete suite from the repository root with a visible CUDA GPU for the modern tests. Use absolute paths to the virtual environments’ Python entry points. Set `TMPDIR` to a writable, executable filesystem outside the checkout. Two tests create executable fixture drivers there. The runner selects the test modules for each environment and preloads native MMDetection3D before collecting the modern root tests.

```bash
export LEGACY=/absolute/path/to/legacy/bin/python
export HOST=/absolute/path/to/host/bin/python
export UNIDET3D_ROOT=/absolute/path/to/UniDet3D
export TMPDIR=/tmp CUDA_VISIBLE_DEVICES=0
bash tools/run_regression_tests.sh
```

| Workflow | What the standalone check exercised |
|---|---|
| Class increments | Both named replay modes trained through stage 2 on real subsets using the public launchers. Fresh evaluator processes loaded all four new checkpoints. TR3D evaluated 16 seen SUN40 classes on four scenes. UniDet3D evaluated 14 seen ScanNet35 classes on two scenes. |
| Object insertion | A stage-2 TR3D training example contained current and old class labels after sampling 20,000 points. A UniDet3D example contained three inserted objects and 28,561 matching point and superpoint rows. |
| Growing vocabulary | Both public preparation commands generated all six stage configurations for both replay modes. The regression suite exercised cross-stage bank reads and training orchestration using controlled fixtures. |

A fresh legacy Python 3.9 environment on the RTX 3090 host used the pinned dependency versions and cached native wheels. Dependency checks, sparse CUDA forward/backward, MMCV CUDA NMS and evaluation of the released SUN40 stage-5 checkpoint on four scenes passed. Run the legacy class configs from the source root so their relative base configs resolve.

A fresh modern Python 3.9 environment on the same host used 142 dependency wheels whose hashes were checked against their public artifacts. MinkowskiEngine and Segmentator were rebuilt from their pinned sources. The installation passed its dependency check and four native GPU adapter tests. A new evaluation of the saved ScanNet35 S5 object-replay checkpoint matched the existing stage-2 metrics exactly across 14 seen classes on two scenes. [UniDet3D environment instructions](../adapters/environment/README.md)

The preceding Chapter 12 checks compared 312 object crops from 18 scenes across the six domains with the reference extractor. They exercised every earlier-to-later domain pair and all five bank transfers. Each growing-vocabulary detector also took a real stage-2 optimization step with its own teacher and pasted ScanNet crops on an ARKitScenes example. Both teachers produced predictions and the configured filter accepted zero teacher targets in those examples.

These subset checks establish training, replay and evaluation behavior at the stated boundaries. The [benchmark tables](benchmark_results.md) include five completed full-schedule class-incremental object-replay runs. Distributed training, exact within-stage resume and installation on other hardware remain unverified by these checks.

Upstream pins are LDMR `ab67f3d7a3e6e98c6f66182832bb37e8656cceaa`, TR3D_OBJ `cd667a180c3cbf4eae29cf779ea907592400266f` and UniDet3D `940a730a09711b0bf266fd972504da29a83b91f6`.

## Archived October 30 research status

The [Week 7 research status](WEEK_7_STATUS.md), updated October 30, supersedes the dated status below. ScanNet S3 LDMR, SUN TR3D S3 LDMR, ScanNet S5 FT and pseudo-only have completed. Shared-base S5 AP25/AP50: FT 6.7842/5.2373, pseudo 36.0918/21.6427, LDMR 38.8157/24.9411. Pseudo training/audits/sealing succeeded; only the original post-result comparison failed, and its replacement completed. At the October cutoff the recovered SUN S5 run had stopped during stage-2 validation. Its later completion is documented under [SUN base recovery](#sun-base-recovery-after-failed-post-training-collection). See the status for receipts, cohort analysis and next priorities.

## Recorded local results

The [four benchmark tables](benchmark_results.md) are the current score reference. The original October handoff recorded these two scene-replay measurements. For each command, set `RUN` to the record’s directory on the shared workspace and use the [evaluation setup](#evaluation-setup).

| Detector | Dataset/protocol | Method | Seed | Final AP25 (%) | Final AP50 (%) | Checkpoint record | Evaluation command |
| --- | --- | --- | --- | ---: | ---: | --- | --- |
| TR3D | SUN40 S5 | LDMR (scene) | 200 | 23.9048 | 14.1081 | [October run record](results/benchmarks/tr3d-sunrgbd-s5-ldmr-october.json) | `legacy tools/eval_incremental.py configs/memory/sunrgbd_s5_ldmr.py "$RUN/checkpoint.pth" --eval mAP --seed 200 --metrics-out "$OUT.json" --cfg-options "data.val.data_root=$RUN/data" "data.val.ann_file=$RUN/val.pkl"` |
| UniDet3D | ScanNet35 S5 | LDMR (scene) | 201 | 38.8157 | 24.9411 | [Run record](results/benchmarks/unidet3d-scannet-s5-ldmr.json) | `host "$SRC/adapters/tools/evaluate_stage.py" --config "$RUN/resolved_stage.py" --checkpoint "$RUN/checkpoint.pth" --val-info "$RUN/val.pkl" --upstream-root "$UNIDET3D_ROOT" --seed 201 --work-dir "$OUT"` |

## Shared ScanNet base branches (October 27, 2026)

`adapters/tools/run_sequence.py --import-base /absolute/completed/donor` reuses
stage 1 read-only for ScanNet35 S3/S5 fine-tuning or pseudo-labeling branches.
Use a new output directory, `--recipe custom --memory-mode none --target-mode boxes`,
and the donor's exact stage setting, full input paths, upstream root, seed, epochs,
batch size, workers and validation interval. Add `--pseudo` for the pseudo branch.
For the completed S5 seed201 donor, those settings are 180 passes, batch size 8,
2 workers and validation every 15 passes. `--epochs` is already in host passes for
`custom`; do not use 12 here. Subsequent stages use fresh optimizers and the existing
strict checkpoint expansion and actual-loaded-tensor hook.

Import checks stopped donor status, successful base commands, original source/input
hashes, all sealed base artifacts, natural stage records, exact default sampling
receipts when reviewing was enabled, resolved base configuration, and finite
checkpoint/optimizer evidence. It supports no-memory or scene donors; destination
replay/LD/reviewing and chained imports are intentionally rejected. It never copies
the donor optimizer into the next stage. This is a historical shared initialization:
it does not establish that different source versions would train identical bases.
Both source identities and original command records remain in branch status;
completed-result receipts explicitly include the shared-base identity.

`--import-base` and `--continue-from` are separate and mutually exclusive.
Continuation of an imported-base branch is currently rejected rather than losing
its provenance. The donor directory, source snapshot and inputs must remain
available for final verification. A running donor is not eligible.

The workspace receipt `week7_runs/base_import_validation/final/real_base_report.json`
records real S5 base import plus CPU loading of all 358 expanded next-stage tensors.
The accompanying `loaded_initialization.json` is produced by the same host hook
used before training. The fixture checked initialization. The later shared-base fine-tuning and pseudo-labeling runs have separate final validation and checkpoint records in the benchmark tables.

### SUN stage-exposure correction (2026-10-28)

The named SUN LDMR host recipe now reads the original SUN config's `epoch_map`
and converts each nominal epoch count to 15 full passes. SUN S5 therefore uses
75/30/30/15/15 passes, with validation every 15 passes. `arguments.json` records
`stage_epochs`; scalar `epochs` is the first-stage duration for compatibility.
Training, PolyLR horizons, teacher checkpoint selection, LD/review boundaries,
stage seals and final audits use each stage's actual duration. ScanNet schedules
and historical scalar-schedule receipts retain their previous behavior.

The earlier uniform 180-pass SUN run was intentionally stopped and superseded;
its artifacts are retained and must not be admitted as the corrected experiment.
Even its epoch-75 checkpoint has a different LR trajectory (PolyLR end 180), so the
replacement starts from scratch. This matches original SUN data-pass exposure,
not TR3D architecture/optimizer/batch-size parity: UniDet3D's native detector and
optimizer, batch size 8 and the documented geometry grouping remain explicit differences.


## SUN base recovery after failed post-training collection

`adapters/tools/run_sequence.py --recover-base /absolute/recovery_receipt.json`
is a separate, narrowly scoped SUN40 S5 LDMR path. It accepts a verified completed
75-pass base whose wrapper failed during post-training LD collection. It does
not resume the optimizer or retrain the base. `--recover-base`, `--import-base`
and `--continue-from` are mutually exclusive.

The recovery receipt binds original failed commands and sources, finite completed
training and full validation evidence, original epoch sampling, separately
successful LD/bank commands, and a read-only stage view joining those artifacts.
The failed training-wrapper return code remains in the resulting sequence. Audit
readers accept it only with the matching recovery receipt and successful recovery
operations; other failed commands remain fatal. The final result exposes the
recovery provenance and differing source revisions.

Continuation requires identical inputs and recipe settings, unchanged model,
training, data and policy code, and the exact inference implementation used by
recovery. Only explicitly enumerated recovery/orchestration files may differ.
Normal completed-prefix continuation still requires identical source manifests.
This is not a general mechanism for bypassing failed runs or changing recipes.

The concrete Week7 receipt builder and queue are in the workspace under
`week7_runs/sun_s5_recovered_continuation/`. The original failed run and repaired
LD/bank outputs remain separately preserved. The Week 8 continuation subsequently completed all five stages. Final training validation measured 10.9456% mAP@0.25 and 5.3761% mAP@0.50 on SUN40. The benchmark tables use the later repaired-annotation run for the UniDet3D S5 scene-replay cell. [Recovered-run checkpoint, evidence and command](results/benchmarks/unidet3d-sunrgbd-s5-ldmr-recovered.json)

For a stopped recovered branch with additional completed stages, the explicit
`--continue-recovered /absolute/receipt.json --continue-recovered-sha256 HASH`
path can inherit its completed prefix into a new work directory. It is mutually
exclusive with the other import/recovery options. The receipt pins the stopped
run's arguments, status, source and input manifests. Every inherited stage seal
and the original recovery receipt is verified; the historical failed command
remains failed. This starts a fresh optimizer only for the next unfinished stage.

The source migration permits changes only to `sequence.py`, `recovered_base.py`
and `run_sequence.py`, plus the added `recovered_continuation.py` validator.
Teacher, detector, data, replay and schedule implementations must remain
byte-identical, and external sources cannot move or change. Both source trees
must remain available for subsequent audits. The Week8 preparation is under
`week8_runs/sun_recovered_prefix/` in the workspace. This mechanism does not fix
GPU-memory exhaustion; its conditional queue requires a successful bounded
memory probe before attempting the full remaining sequence and final audits.

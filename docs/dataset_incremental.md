# Dataset incremental detection

The November 12 six-domain integration is documented in the [current protocol guide](cdcil_protocol.md). Earlier sequence descriptions below retain their historical protocol identities.

The six-dataset protocol is ScanNet → ARKitScenes → S3DIS → MultiScan → 3RScan
→ ScanNet++. It uses native UniDet3D dataset vocabularies, including ScanNet18.
The existing ScanNet35 and SUN40 class-incremental experiments remain distinct.

Both detectors provide scene and object replay for this protocol. See the [launcher and memory selectors](researcher_handoff.md#select-a-replay-unit). Each fine-tuning stage trains only
on the current dataset, transfers all preceding model weights, starts a fresh
optimizer, and evaluates every dataset seen so far. Stage six therefore evaluates
all six domains from the final checkpoint. The native six-dataset union classifier
is fixed from initialization; its vocabulary is known, but future training samples
are unavailable. Exact-name sharing follows upstream, including its spelling and
unmerged synonyms. Native geometry, per-domain loss settings and class projection
slots retain their original order, independent of the training sequence.

At the initial implementation checkpoint, this baseline had passed native model construction, all six class projections,
strict checkpoint schema checks and an actual hook test detecting incorrect loaded
weights. It has not completed six-domain training. Pseudo labeling is wired through teacher generation, original LDMR filtering, native affine transforms and the UniDet3D criterion. Positive target injection and loss gradients are verified, while real six-domain teacher/training execution remains pending. TR3D now has a native annotation bridge, per-domain evaluator and original-runner fine-tuning stage entry point. The current launchers also support scene LDMR and object replay. See [method lineage](dataset_method_lineage.md) for inherited components and explicit transfer choices.

## Data

Use the prepared archives linked from the [official UniDet3D repository](https://github.com/filapro/unidet3d)
at [the authors' dataset repository](https://huggingface.co/datasets/maksimko123/UniDet3D).
Week 6 downloads pin revision `45363ba262aefff6c0e1baa48146ec452de5fa4c`, verify
LFS SHA256 and size, then safely extract into separate directories. Existing
shared data is unchanged. Set each root to the directory containing its native
annotation pickles. In the pinned archives, MultiScan and ScanNet++ keep theirs
under `bins/`. Each root path must contain its native dataset name, as the
upstream model and evaluator route data by that path component.

A roots JSON maps `scannet`, `arkitscenes`, `s3dis`, `multiscan`, `3rscan` and
`scannetpp` to their prepared directories. The Week 6 data queue produces this
file only after all six native input audits pass. Audits check annotations,
point and required mask row counts, disjoint train/validation paths and the first
transformed sample for every annotation file. They do not establish detector AP.

Prepare a JSON file with absolute paths to each extracted dataset. For example, `roots.json` can contain:

```json
{
  "scannet": "/datasets/scannet",
  "arkitscenes": "/datasets/arkitscenes",
  "s3dis": "/datasets/s3dis",
  "multiscan": "/datasets/multiscan/bins",
  "3rscan": "/datasets/3rscan",
  "scannetpp": "/datasets/scannetpp/bins"
}
```

Set `SRC` to this repository root, `HOST` and `LEGACY` to the two Python executables, `UNIDET3D_ROOT` to the pinned upstream checkout, `ROOTS` to your roots JSON, and `OUT` to an absolute directory for your own outputs. Generate both exports for each dataset in a fresh directory. The output pickles reference the original data files, so retain those files at the same paths.

```bash
mkdir -p "$OUT/exports"
cd "$OUT"
export PYTHONPATH="$SRC/adapters:$SRC/adapters/ldmr_cdcil/reference:$UNIDET3D_ROOT"
for dataset in scannet arkitscenes s3dis multiscan 3rscan scannetpp; do
    for split in train val; do
        "$HOST" "$SRC/adapters/tools/export_dataset_infos.py" --upstream-root "$UNIDET3D_ROOT" \
            --roots-json "$ROOTS" --dataset "$dataset" --split "$split" \
            --output "$OUT/exports/${dataset}_${split}.pkl" || exit 1
    done
done
export EXPORTS="$OUT/exports.json"
"$HOST" - "$ROOTS" "$OUT/exports" "$EXPORTS" <<'PYTHON'
import json
import sys
from pathlib import Path

roots, directory, manifest = map(Path, sys.argv[1:])
exports = {}
for domain in json.loads(roots.read_text()):
    exports[domain] = {}
    for split in ("train", "val"):
        path = (directory / f"{domain}_{split}.pkl").resolve(strict=True)
        exports[domain][split] = str(path)
with manifest.open("x") as stream:
    json.dump(exports, stream, indent=2)
PYTHON
```

## Launch with replay

Use the variables and manifests above. Each command starts a full six-stage training sequence. Choose one and give it a fresh work directory. The scene driver dispatches to the selected detector interpreter.

```bash
# Object replay, TR3D
(cd "$SRC" && PYTHONPATH="$SRC:$SRC/adapters" "$LEGACY" "$SRC/adapters/tools/run_tr3d_dataset_sequence.py" \
    --method tr3d_obj --exports-json "$EXPORTS" --work-dir "$OUT/fixed-tr3d-object")

# Object replay, UniDet3D
"$HOST" "$SRC/adapters/tools/run_dataset_sequence.py" --host-python "$HOST" \
    --upstream-root "$UNIDET3D_ROOT" --roots-json "$ROOTS" --exports-json "$EXPORTS" \
    --method tr3d_obj --target-mode boxes --work-dir "$OUT/fixed-host-object"

# Scene replay on either detector. Set backend=unidet3d for UniDet3D.
backend=tr3d
"$HOST" "$SRC/adapters/tools/run_dataset_ldmr_sequence.py" --backend "$backend" \
    --host-python "$HOST" --legacy-python "$LEGACY" --upstream-root "$UNIDET3D_ROOT" \
    --roots-json "$ROOTS" --exports-json "$EXPORTS" --work-dir "$OUT/fixed-${backend}-scene"
```

## Detached fine tuning

Run with the separate modern host Python. Omit the legacy repository root from
PYTHONPATH. Supply a new work directory and write the console log outside it:

```bash
nohup setsid /path/to/host/bin/python /path/to/repo/adapters/tools/run_dataset_sequence.py \
  --host-python /path/to/host/bin/python --upstream-root /path/to/UniDet3D \
  --roots-json /path/to/dataset_roots.json --work-dir /path/to/new/dataset_finetuning \
  --epochs 180 --validation-interval 15 --batch-size 8 --workers 2 --seed 200 \
  > /path/to/new_dataset_finetuning.log 2>&1 < /dev/null &
```

The 180-pass schedule is an initial experimental setting, not the original joint
training's 1024-epoch recipe. Training uses the whole official current-domain
split, removing the joint config's balancing partitions. S3DIS retains its native
training areas and validation area. No pretrained detector is silently inherited.

The sequence records commands, source hashes, stage checkpoints and final metrics.
Checkpoint hooks tag protocol/stage and verify every actually loaded tensor before
training. Continuation from a partial stage is not implemented. Never reuse an
existing work directory. `train_dataset_stage.py --preflight-only` checks one
stage's actual inputs without training; stage two onward also requires its genuine
preceding protocol-tagged checkpoint.

Final tables accept completed, audited final-stage results only. Use both IoU
thresholds and take an unweighted arithmetic mean across the six datasets; an
incomplete six-dataset row has no Avg. Published best-trial joint results are
separate from checkpoint evaluation and fresh training reproduction.

## Pseudo labels and matched controls

Use `--method pseudo --target-mode boxes` on `run_dataset_sequence.py`. It freezes
the preceding completed teacher, predicts on current-domain geometry, filters
old-only labels using the existing LDMR policy, then trains with native box and
distance targets. Compare against `--method fine_tuning --target-mode boxes`
under identical schedules. The default `native` fine-tuning target path remains
available for checking the original UniDet3D behavior.

`--diagnostic-scene-limit 2 --epochs 1 --validation-interval 1 --batch-size 1`
checks execution on two scenes per annotation file. These runs are explicitly
tagged diagnostics and cannot populate the benchmark. The actual six-stage
transition and teacher path must pass before a full training queue starts.

## TR3D data bridge and stage training

Run `adapters/tools/export_dataset_infos.py` in the modern environment to export
each native dataset split without copying point clouds. Its output preserves
native GT and global class mappings. An exports JSON maps each dataset name to
its `train` and `val` pickle paths. Run `train_tr3d_dataset_stage.py` with that JSON
in the legacy environment, a new work directory and the dataset stage number.
Stage two onward requires the preceding checkpoint. The original legacy runner,
TR3D model and AdamW optimizer perform training; final evaluation uses
`evaluate_tr3d_dataset_stage.py`. For dataset LDMR, use the [scene sequence driver](#launch-with-replay).

### TR3D dataset pseudo supervision

For stage two onward, `generate_tr3d_dataset_pseudo.py` takes `--exports-json`,
`--teacher-config` (the preceding resolved native TR3D stage), `--checkpoint`
(its final epoch), `--stage` and a new `--output` JSON path. It uses the original
detector and native point-only inference pipeline. Old seen class rows are
masked before the original proposal top-k and NMS; only names absent from the
current native annotations are retained afterward. This matters for the fixed
union classifier because future rows must not displace learned proposals.

After the detached teacher command succeeds, run `train_tr3d_dataset_stage.py`
with `--method pseudo --pseudo-labels /path/to/teacher.json`, the same
`--previous-checkpoint`, and the ordinary dataset-stage arguments. At stage one,
use `--method pseudo` without a pseudo artifact. Dataset construction validates
the teacher backbone, protocol, checkpoint identity, input/source hashes and
scene coverage. Original LDMR confidence/NMS/cap/visible-GT filtering selects
boxes, which merge before the original training pipeline's affine transforms.
Global labels and native gravity centers/yaw are retained. Pseudo targets never
attach to validation or teacher datasets.

`--preflight-only` on the teacher CLI builds the actual original model and
checks native point inputs without detector predictions. It needs no checkpoint
and writes a preflight receipt, which training cannot consume as pseudo labels.
`--diagnostic-scene-limit 2` bounds both teacher and training execution checks;
these must remain separate from full-data accuracy results.

The TR3D pseudo path has passed focused tests and real native-data input/model
checks for all five incoming domains, including positive fixture boxes through
the existing training transforms. Trained-teacher inference, real detector
loss/backward and six-stage pseudo training still require GPU acceptance. No
TR3D pseudo benchmark accuracy is established by the CPU checks.

### Six-stage TR3D launcher

`run_tr3d_dataset_sequence.py` runs the native six-domain order for fine-tuning
or pseudo supervision. Use a new work directory and launch detached:

```bash
nohup setsid /path/to/legacy/bin/python /path/to/repo/adapters/tools/run_tr3d_dataset_sequence.py \
  --exports-json /path/to/native_exports.json --work-dir /path/to/new_sequence \
  --method pseudo --epochs 12 --repeats 15 --batch-size 16 --workers 2 --seed 200 \
  > /path/to/new_sequence.log 2>&1 < /dev/null &
```

Use `--method fine_tuning` for the matched baseline. For an explicitly diagnostic
sequence, set `--epochs 1 --repeats 1 --batch-size 1 --workers 0
--diagnostic-scene-limit 2`. `--plan-only` validates all native exports and prints
the exact commands without creating a training directory or launching stages.
Run GPU commands only when their target GPU is available.

Every teacher binds to the preceding final checkpoint and resolved config.
Every stage checks finite model/optimizer state, fixed tensor schema, the exact
requested method/schedule/scope, and actual loaded-transfer receipts. Source,
metadata and accepted artifacts are hashed and rechecked before advancing.
Teacher failure prevents the next training stage. After six stages, the launcher
runs the CPU checkpoint audit and final native evaluation on all six domains,
checking both IoUs and evaluation artifact identities. An existing output
directory is rejected; partial-run resume is not implemented.

CPU tests exercise the orchestration with explicit fixture training/teacher
commands and the real checkpoint auditor. Four real-manifest plans cover both
methods in diagnostic and full scope. This validates command chaining and
failure handling; real six-stage TR3D detector execution remains pending.
The launcher does not automatically admit results to benchmark tables.

Resolved legacy stage configs use `ldmr_tr3d.config_io.write_resolved_config`.
The native `Config.fromfile` round trip is checked without relying on YAPF's
removed `verify` argument. No shared package change is required.

The TR3D bridge follows native UniDet3D `nanmean` for categories without validation GT and records undefined class metrics as null. Dataset-aware LDMR scorer/bank/review adapters are implemented as utilities. Online training hooks and detector measurement acceptance remain required before enabling the method.

## Dataset learning-dynamics measurements

New native stage or sequence runs can opt into `--save-ld-initialization`. This
saves actual detector weights before any optimizer update as `initialization.pth`,
after verifying the previous stage loaded exactly. Existing frozen experiments
keep their original checkpoint behavior.

The actual native Runner lifecycle has been checked on CPU for stages one and
two, stopping in `before_train` before any forward pass or optimizer update.
Both saved all 358 tensors exactly at epoch zero; stage two also matched its
actual preceding checkpoint. Detector trajectory collection remains a separate
GPU acceptance step.

`adapters/tools/collect_dataset_ld.py` takes the stage's `--config`,
`--exports-json`, `--roots-json`, `--upstream-root`, a new `--output` directory,
and ordered `--checkpoint 0=/path/initialization.pth --checkpoint N=/path/epoch_N.pth`
arguments. Later stages also require `--replay-seats`, a JSON list of
`{"scene_id": "<dataset-qualified bank ID>", "save_stage": 1}` objects from the
preceding bank. Current scenes come from the native training exports; only those
explicit saved old seats enter the measurement pool. No validation scenes or
pseudo targets enter this pool.

The collector retains native inference transforms and box geometry, maps native
predictions into the exact-name global vocabulary, and calls the original LDMR
F1/.25 matcher and Design2 scorer. Each snapshot binds checkpoint, geometry,
annotations, inference policy, source versions and seed hashes. `complete.json`
is written only after all requested detector measurements and integrity checks
succeed. Partial output is not accepted evidence. Launch collection detached on
an available GPU.

For a CPU input check, use `--preflight-only` without checkpoint arguments. It
checks the actual geometry pipelines and writes `preflight.json`; it produces no
detector observations or collection completion seal. `--diagnostic-scene-limit`
limits current-domain scenes while retaining every requested replay seat. These
checks do not establish online replay/review integration or benchmark accuracy.

Consumers use `load_dataset_collection` with the planned measurement steps and
the externally recorded `complete.json` SHA256. It rechecks artifact, checkpoint,
input and source hashes, native seat coverage and original Design2 scores.
`update_dataset_bank_from_collection` additionally compares the current bank
candidates with the sealed native paths, boxes and labels before calling the
original bank selector. Diagnostic collections are rejected by default. Synthetic
receipt tests exercise these rejection paths; actual detector collection and
online training integration remain separate acceptance work.

## Explicit recovery of a historical context digest

Old online collections can record a digest before JSON converts integer native
label-map keys to strings. New online collection normalizes the persisted JSON
representation before hashing. Existing artifacts remain unchanged.

For the verified full stage-one case, `dataset_context_recovery.recovery_payload`
creates a separate receipt bound to the original collection completion hash.
It reconstructs only `label_mapping` and `label2cat` in the first native
validation dataset's metainfo and requires the resulting digest to equal the
original recorded measurement digest. Unsupported structures, other stages,
diagnostic collections and any other digest mismatch are rejected.

`audit_dataset_ldmr_stage.py` and `update_dataset_bank.py` accept the explicit
pair `--context-recovery RECEIPT --context-recovery-sha256 SHA256`. Without it,
loading remains strict. Recovery does not skip checkpoint, snapshot, source,
input, native-target or Design2-score checks. Acceptance and bank receipts retain
the recovery proof; bank reload verifies it again. Write new audit/bank outputs,
preserve the original failed command and artifacts, and keep recovery distinct
from sequence continuation or final benchmark admission. Recovery alone does
not provide stages two through six or authorize relabeling an incomplete run as
complete.

A recovered full UniDet3D stage one can now be imported with
`run_dataset_ldmr_sequence.py --import-stage1 RECEIPT --import-stage1-sha256 SHA256`.
Create the receipt using `dataset_stage1_import.seal_import` only after the
separate recovery supervisor completes both native checkpoint audit and original
bank publication. The importer verifies recovery history, all original evidence,
recipe/data identities, audit and bank bindings, and source compatibility.
Detector/data/policy sources must match; the online hook may differ only by the
exact persisted-JSON normalization. Recovery/orchestration changes are explicit.

The new sequence stores `imported_stage1` provenance and runs only stages 2–6.
Its first teacher and initialization use the original final checkpoint, and its
first replay pool uses the recovered bank. Stage 2 starts a fresh optimizer.
Final sequence audit verifies the imported stage separately and requires all
remaining ordered operations, stage audits and bank links. Neither the original
failed audit nor its run status is rewritten. Plan-only mode validates the same
import and shows only the remaining operations without launching training.

TR3D dataset configurations now use `FiniteOptimizerHook`: the original clipped
optimizer update is retained for finite gradients; a nonfinite loss or gradient
norm raises before the optimizer step and writes `optimizer_failure.json`.
This is failure detection, not a numerical repair or a policy for skipping batches.
Frozen historical experiments retain their original optimizer hook. The historical
pseudo S3DIS failure recorded NaN gradients by its first logged iteration 50,
then zero losses until the final checkpoint audit rejected it. Its finite stage-2
checkpoint is retained; restarting from that checkpoint requires a separate,
validated diagnosis and continuation plan.

### Opt-in TR3D dimension exponential backward repair (November 4)

`TR3DHead.zero_gradient_bbox_exp=True` uses a local exponential operation whose
backward returns zero where the incoming derivative is exactly zero. Forward
values, including overflow, are unchanged. Nonzero invalid derivatives remain
nonfinite and require the strict `FiniteOptimizerHook` to stop before updating
weights. The default is false, preserving existing recipes.

This addresses the captured stage-3 pseudo failure where unused overflowed box
dimensions produced `0 * Inf` in backward. The earlier global-patch diagnostic
passed 1,000 updates; the local implementation passed 15 CPU numerical/head/
optimizer tests. Its separate frozen 1,000-update GPU validation is queued in
`week8_runs/tr3d_local_exp_repair/`. Full-run repaired accuracy is pending.

## Audited two-stage continuation

The UniDet3D sequence CLI additionally accepts `--import-prefix RECEIPT
--import-prefix-sha256 SHA256`. This path is restricted to the completed
ScanNet/ARKit stages of the S3DIS recovery case. It requires the original failed
run, exact input/source identities, accepted checkpoint and bank artifacts, and
the pinned CPU-tested pipeline repair. It is mutually exclusive with
`--import-stage1`. Use a new output directory; stages 3–6 start from the accepted
stage-2 detector and replay bank, with a fresh stage-3 optimizer.

The importer rechecks the historical stage-one recovery and stage-two audit,
preserves the failed stage-three history, and rejects recipe or source drift.
`--plan-only` verifies these inputs and writes a continuation plan without GPU
training. A plan is not evidence of completed training. The final sequence audit
must still cover all six stages and their bank chain.

## All-domain joint recipes

Both `train_dataset_stage.py` and `train_tr3d_dataset_stage.py` support
`--method joint` at stage 6. The joint recipe combines the six official training
partitions with no incremental teacher or replay bank and evaluates the final
model on each native validation partition. It uses 180 passes for UniDet3D or
12 epochs with 15 repeats for TR3D. This is a separate all-data baseline, not a
continuation of an incremental checkpoint or an implementation of incremental
memory. CPU preflights passed; full joint training results remain pending at the
November 5 publication cutoff.

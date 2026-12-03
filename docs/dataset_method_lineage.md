# Dataset incremental method lineage

The dataset-incremental work extends the original detector implementations.
It retains their model parameters, backbones, losses and training frameworks.
The table below identifies each inherited component and the changes needed for
sequential domains.

| Component | Original implementation retained | Incremental adaptation |
| --- | --- | --- |
| UniDet3D detector | `reference/UniDet3D/unidet3d/unidet3d.py`, SpConv UNet, transformer encoder, native criterion and per-domain geometry slots | Thin detector subclass inherits the maintained input-ownership and bounded-prediction fixes; explicit dataset routing |
| UniDet3D data | Original ScanNet, ARKitScenes, S3DIS, MultiScan, 3RScan and ScanNet++ parsers and transforms | Current-domain training and all-seen validation; indexed subclasses preserve sampler-selected scene identities |
| UniDet3D classifier | Same exact-name union, output parameters and native per-domain row order | Pseudo training adds old-only rows to the current domain projection; evaluation uses original native rows. Native evaluation logits match exactly with identical weights |
| Pseudo filtering | LDMR `pseudo_label_utils.py`: original class NMS, confidence/cap order and visible-GT conflict filtering; thresholds read from the existing LDMR ScanNet config | Global exact-name labels; only previously learned names absent from current annotations are eligible. Six-domain stage six uses the existing stage-six threshold |
| Pseudo geometry | Native gravity-centered boxes; native flip, rotation and scale transforms | Construct explicit natural boxes from native compact instance masks when needed; merge teacher boxes before affine augmentation. Disable elastic warps for this box path. Both methods can use matched box targets |
| TR3D detector | Original `MinkSingleStage3DDetector`, MinkResNet34, TR3D neck/head, SUN rotated-box regression and AdamW | Fixed 99-class native union head; retain SUN name-based assignment levels with level zero for previously unspecified names |
| TR3D data | Native UniDet3D parsers export annotations; original legacy loader, alignment, augmentation and formatting | Portable annotation bridge keeps point files, native boxes/labels and ScanNet alignment. Use original TR3D ScanNet RGB normalization for the prepared archives |
| TR3D evaluation | Original indoor evaluator and native UniDet3D undefined-class convention | Project global predictions into each native vocabulary; exclude undefined per-class AP with nanmean and serialize undefined values as null |

UniDet3D is pinned at `940a730a09711b0bf266fd972504da29a83b91f6` and
original LDMR at `ab67f3d7a3e6e98c6f66182832bb37e8656cceaa`.
The maintained legacy detector already contains the Week 5 repairs. This work
adds adapter files; it does not replace those original model implementations.

Dataset increments differ from the original disjoint class increments. A class
such as chair can be fully annotated in several consecutive datasets. Pseudo
supervision must therefore exclude names the current dataset already annotates,
while still supervising old names absent from it. No synonyms are guessed or
merged beyond the exact-name union used by native UniDet3D.

The teacher sees point geometry and superpoints without GT boxes or semantic
or instance masks. Its projection includes all previously learned names during
softmax; current annotated names are discarded afterward. A ScanNet-only teacher
retains its learned axis-aligned geometry on the first rotated domain, rather
than using yaw parameters that have not received training. Rotated pseudo boxes
retain their yaw for supervision; LDMR filtering uses AABB envelopes. These are
explicit dataset-transfer decisions, not published LDMR reproduction claims.

Dataset-aware adapters feed the original Design-2 scorer, scene-bank selector
and review sampler with qualified scene IDs and exact saved native visibility.
Standalone native detector LD collection passed real initialization/trained-weight
inference on two ARKit scenes plus one saved ScanNet seat. Its completed-collection
consumer verifies artifact hashes, planned measurement boundaries, native GT
geometry and exact candidate coverage before original-bank mutation.

TR3D dataset pseudo supervision passed a six-stage diagnostic, trained-teacher
inference on incoming ARKit scenes and controlled positive-pseudo loss/backward.
The positive backward test uses a withheld native target fixture; it must remain
separate from trained-teacher prediction evidence. Diagnostic AP is excluded from
benchmark tables. Both detectors' full FT/pseudo sequences remain pending.

`dataset_replay_host.py` adds native scene replay and a main-process reviewing
sampler for UniDet3D. Exact qualified bank seats select native training rows,
including separate S3DIS area annotation files. Replay keeps its saved-domain
GT and native class/geometry projection. The sampler reuses original LD-drop
weights and coverage sampling, changes membership only at explicit review
boundaries and shuffles within that membership per epoch. Persistent workers
receive the changed sampler indices. Wrong measurement coverage and native
refetch substitutions fail explicitly. Eleven focused native-host tests pass,
including a persistent-worker review transition. Actual CPU replay pipelines across all five transitions pass on 32 transformed
samples from all six domains, including all five S3DIS training areas. Subset
selection occurs in place on owned native datasets to preserve S3DIS transforms
bound to their dataset. Local evidence is under
`week6_audit/continuation_20261021_2350/` at the workspace root.

Online measurements, saved-scene replay, original reviewing and stage-end bank
persistence are now wired into full six-domain LDMR training for both backbones.
Full dataset LDMR accuracy is pending; successful input construction does not
establish trained-detector correctness. Frozen baseline sources stay separate
from these maintained adapter changes.

Validation evidence is local under
`week6_audit/dataset_integration_20261020/`: native real-data pipelines for five
available datasets, explicit positive fixture pseudo injection, legacy export
checks and actual TR3D model/data construction. Focused tests additionally verify
LDMR filter parity, native evaluation-logit equality, old-only-row loss gradients,
loaded checkpoint equality and per-domain evaluation projections. No six-dataset
AP result is established by these checks.

Two official ScanNet training scenes have empty detection GT. The dataset detector handles these as negative examples by returning an empty distance-assignment matrix. Its nonempty distance assignment is inherited from UniDet3D. Native segmentation-to-box conversion and loading of these two actual scenes are checked separately.

The experimental `DatasetLDReviewHook` now observes the live native detector at
initialization and original reviewing boundaries. It saves independent exact
measurement checkpoints, preserves module modes and training RNG during probes,
and updates the main-process sampler without rebuilding the optimizer. Fixed
native geometry, saved GT, source hashes and the actual training configuration
are bound into the measurement context. Completed collections also verify each
review receipt by rerunning the original deterministic weighting/sampling.
`dataset_geometry.py` shares the annotation-free pipeline with the standalone
collector and teacher; loading a JSON context restores native scale tuples and
ScanNet alignment arrays.

`train_dataset_ldmr_stage.py` now supports full official data. It combines
current pseudo supervision and saved native replay in one continuous native
Runner, observes all current/replay seats and updates the sampler at original
review boundaries. `audit_dataset_ldmr_stage.py` checks finite detector/optimizer
states, exact loaded initialization, final observation weights and original
review receipts. `update_dataset_bank.py` uses original legacy Design-2 selection
and checkpoint persistence, with immutable per-stage bank directories.

`ldmr_tr3d/dataset_online.py` supplies the equivalent original TR3D path. Saved
native scenes keep their original domain GT; current-domain pseudo targets are
never attached to replay. Empty native GT is retained rather than silently
refetching a different scene. A subclass of the original epoch runner supplies a
main-process review sampler while keeping one optimizer/scheduler throughout the
stage. RepeatDataset exposure and batch padding are retained. Observation uses
the live detector with points/alignment only, restores RNG/module modes and
checks that weights did not change. Checkpoint epoch zero records the actual
loaded detector before its first optimizer update.

`run_dataset_ldmr_sequence.py` chains all six stages for either backbone. Each
stage generates its teacher from the preceding final detector, prepares a sealed
full training pool, trains with online LD/reviewing, audits the result, and
publishes the original bank before advancing. Every preceding stage is hashed
before later commands consume its detector or replay seats. A final receipt
checks all six stage audits, bank links and all-six-domain evaluation scope.
`--plan-only` writes the full-data plan without executing detector commands.
Explicit diagnostic limits are retained for historical callers on UniDet3D;
the full official-data path is the default. TR3D online LDMR uses full data.

Full native recipe: 180 epochs, batch 8, workers 2, seed 200, bank 120. Full TR3D
recipe: 12 epochs with 15 repeats, batch 4, workers 2, seed 200, bank 120. These
match the respective ongoing FT/pseudo exposure and batch settings. TR3D LDMR
retains the two native empty-GT ScanNet scenes as negative examples; the earlier
FT/pseudo loader could refetch another scene for these indices. Reviewing uses
original fractions rounded to the native runner's epoch boundaries: native
[0,36,72,108,144,180], TR3D [0,2,4,7,9,12]. The latter is rounded at true epochs,
not exact intra-epoch RepeatDataset-pass boundaries. These dataset adaptations
are new experiments and do not claim published LDMR class-incremental parity.

Example full native run (the detached queue selects its GPU):

```bash
python adapters/tools/run_dataset_ldmr_sequence.py \
  --host-python /path/to/native-venv/bin/python \
  --legacy-python /path/to/legacy-venv/bin/python \
  --upstream-root /path/to/UniDet3D \
  --roots-json /path/to/dataset_roots.json \
  --exports-json /path/to/native_exports.json \
  --work-dir /path/to/new-full-run \
  --epochs 180 --batch-size 8 --workers 2 --budget 120 --seed 200
```

For TR3D, add `--backend tr3d --repeats 15` and use `--epochs 12 --batch-size 4`.
The existing full FT/pseudo queues retain priority on both GPUs. Full LDMR is
queued behind them using independent frozen sources. The old waiting two-stage
small diagnostic was retired before executing any GPU command. Full-run scores
and the complete six-domain result will supply the practical correctness
comparison; no new small diagnostic runs were added.

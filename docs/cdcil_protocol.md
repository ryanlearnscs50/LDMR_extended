# Six-domain growing-vocabulary integration

This adapter implements a separate six-domain protocol under `adapters/ldmr_cdcil`.
Historical class-incremental and fixed-union dataset sequences retain their own
identities. Their scores and checkpoints are not relabeled as results of this protocol.

The pinned reference and revision are recorded in
[`contract.py`](../adapters/ldmr_cdcil/contract.py); the vendored source retains its
[license](../adapters/ldmr_cdcil/reference/LICENSE) and [protocol](../adapters/ldmr_cdcil/reference/PROTOCOL.md).
Reference builders and scoring code are upstream work. The maintained adapters
add localized paths, provenance checks, pseudo supervision, replay, learning
dynamics, detector ports, recovery, and orchestration.

| Area | Modules in `adapters/ldmr_cdcil` |
| --- | --- |
| Vocabulary and exposure | `contract.py`, `configuration.py`, `labels.py` |
| UniDet3D execution | `sequence.py`, `ldmr_sequence.py`, `evaluation.py` |
| Pseudo targets | `collect_pseudo.py`, `pseudo_artifact.py`, `pseudo_targets.py`, `mask_pseudo.py` |
| Replay and online observations | `bank.py`, `replay_dataset.py`, `replay_sampling.py`, `ld_online.py`, `ldmr_hooks.py` |
| TR3D execution | `tr3d_sequence.py`, `tr3d_train.py`, `tr3d_transition.py`, `tr3d_recovery.py` |
| TR3D supervision | `tr3d_pseudo.py`, `tr3d_replay.py`, `tr3d_ld.py`, `tr3d_ld_hooks.py` |
| Joint training | `joint_prepare.py`, `joint_train.py`, `joint_evaluation.py` |
| Compatible base reuse | `shared_stage1.py`, `stage1_evaluation.py` |

Use the corresponding detector environment with the codebase `adapters` directory
on `PYTHONPATH`. From the codebase directory, save its absolute path before switching to a directory outside the legacy package. In the UniDet3D environment:

```bash
source_root="$PWD"
cd /tmp
export PYTHONPATH="$source_root/adapters:$source_root/adapters/ldmr_cdcil/reference:/path/to/pinned/UniDet3D"
python -m ldmr_cdcil.sequence --help
```

For TR3D, activate the legacy environment and run `python -m ldmr_cdcil.tr3d_sequence --help` with the adapters and vendored reference directories on the Python path. The module CLI describes preparation and explicit execution;
preparation alone is not training. Real execution requires native datasets,
the verified initialization checkpoint, and the appropriate compiled operators.
Source/data receipts bind the prepared configuration to execution and reject drift.

Select `--method tr3d_obj` for object replay on both detectors. Each stage publishes self-contained crops; subsequent stages paste them into current training scenes. UniDet3D requires the six-domain training export manifest via `--exports`. The [replay handoff](researcher_handoff.md#select-a-replay-unit) includes the CPU verification commands.

## Launch with replay

Prepare `ROOTS` and `EXPORTS` following the [six-domain export commands](dataset_incremental.md#data). Use the same absolute `SRC`, `HOST`, `LEGACY`, `UNIDET3D_ROOT` and `OUT` paths. UniDet3D initializes its first-stage backbone from the 230,405,995-byte `oneformer3d_1xb4_scannet.pth` asset. Download it, set `BACKBONE` to its absolute path, and check the digest before training. [OneFormer3D v1.0 checkpoint](https://github.com/filaPro/oneformer3d/releases/download/v1.0/oneformer3d_1xb4_scannet.pth)

```bash
printf '%s  %s\n' 9ba46231ff62d831c24d1e42e99e0e8c61978857d7f0475e39e002cce34cb7b6 "$BACKBONE" | sha256sum --check
```

Choose `tr3d_obj` for object replay or `ldmr` for scene replay. These commands prepare six stage configurations and write `receipt.json` in a new work directory. To launch training, include `--execute` on the command and use a fresh output directory. Two GPUs are required for the reference training schedule. On UniDet3D, `--execute --evaluate` also runs the two final pooled evaluation passes.

```bash
method=tr3d_obj
(cd "$SRC" && PYTHONPATH="$SRC:$SRC/adapters:$SRC/adapters/ldmr_cdcil/reference" \
    "$LEGACY" -m ldmr_cdcil.tr3d_sequence --method "$method" \
    --base "$SRC/configs/tr3d/tr3d_sunrgbd-3d-40class.py" --exports "$EXPORTS" \
    --upstream "$UNIDET3D_ROOT" --output "$OUT/growing-tr3d-$method")

(cd "$OUT" && PYTHONPATH="$SRC/adapters:$SRC/adapters/ldmr_cdcil/reference:$UNIDET3D_ROOT" \
    "$HOST" -m ldmr_cdcil.sequence --method "$method" --roots-json "$ROOTS" \
    --exports "$EXPORTS" --legacy-python "$LEGACY" --upstream "$UNIDET3D_ROOT" \
    --backbone "$BACKBONE" --output "$OUT/growing-host-$method")
```

The protocol retains two ranks and a total batch size of eight. Native incoming
partitions and epoch exposures are preserved. LDMR replay is separately identified
additional exposure; it is not described as identical to fine-tuning exposure.
The growing class counts are 18/26/28/33/33/99 across the six domains.

Final reporting separates the arithmetic mean of per-domain AP from unified
pooled AP. Local native annotation evaluation does not establish exact equality
to external binary GT. Completed results and limitations are in the
[Week 9 report](https://github.com/ryanlearnscs50/sunrgbd-exploration/blob/39c88df834f73e5d51404cc80409ac59bcac4366/12_reusable_memory_codebase/validation/week9/README.md).

CPU tests in `tests/test_cdcil*.py` cover configuration parity, stage transitions,
method contexts, native pseudo supervision, replay, banks, controlled driver
fixtures, and shared-base admission. `LDMR_UNIDET3D_UPSTREAM` supplies an external
UniDet3D source tree for configuration/shared-base tests. The publication check
record lists the actual test split by runtime. Local campaign-collector tests
that require private run directories are not distributed as portable unit tests.

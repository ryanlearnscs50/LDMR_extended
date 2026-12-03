# Sharing an aligned stage-1 base

The six-domain drivers can reuse a completed, compatible stage-1 model and start
training at stage 2. This is independent of historical class-protocol sharing.
It does not shorten the prescribed training of the donor or later stages.

For a comparison that includes LDMR, train **LDMR first** and publish its base only
after stage 1 and its memory bank complete. That run records the observation
trajectory needed by LDMR; matched FT/pseudo branches can inherit its weights.
A completed FT/pseudo base is also reusable between FT and pseudo. It cannot
supply LDMR's missing observation history.

Publication and attachment use the detector's existing Python environment:

```bash
python -m ldmr_cdcil.shared_stage1 publish \
  --receipt /absolute/donor/receipt.json --detector tr3d \
  --output /absolute/shared-bases/tr3d-seed0

python -m ldmr_cdcil.shared_stage1 attach \
  --receipt /absolute/fresh-recipient/receipt.json \
  --bundle /absolute/shared-bases/tr3d-seed0/bundle.json
```

Use `--detector unidet3d` for the modern detector. Both sequence preparation CLIs
also accept `--shared-stage1 /absolute/path/bundle.json`. Execute the prepared
recipient using its normal sequence entry point. Adoption occurs before stage 2;
the usual stage transition and fresh optimizer remain in effect. Do not combine
sharing with a diagnostic run or the older TR3D repair-donor mechanism.

The donor bundle snapshots its campaign receipt, so the donor may continue
training later stages. The original checkpoint, source, data and any LDMR
collection/bank must remain available and unchanged. Keep its frozen source.
A source fingerprint mismatch blocks reuse even if the architectures look alike;
there is no override to silently waive different training code. Prepare the
recipient from the same training source, with only the shared-stage1 orchestration
files updated when necessary. Runtime paths and method bookkeeping can differ;
seed, worker/sampler configuration, model, data, optimizer and schedule must match.

Cross-method inheritance creates a separately identified checkpoint with identical
model tensors, preserving sparse state metadata. Its metadata records donor method,
checkpoint/hash, bundle/hash and consumer method; optimizer state is discarded.
Same-method inheritance retains the original checkpoint hash, including LDMR bank
boundary bindings. Original artifacts are never relabeled or overwritten.

For LDMR, admission also validates the complete observation schedule, original
measurement plan, final observation tensor equality and sealed stage-1 bank.
A final checkpoint, diagnostic history or sparse selection of late checkpoints is
not enough. Joint training and different detectors are not eligible for sharing.

## Historical Week 9 campaign limitation

The current TR3D pseudo base completed before this sharing path was introduced.
Only its late periodic checkpoints remain; the full LDMR observation trajectory
was not collected. It can seed matched FT/pseudo branches, but cannot eliminate
the queued TR3D LDMR stage 1. UniDet3D has a separate architecture and joint runs
train all domains from the outset. Therefore this change does **not** currently
shorten those already scheduled experiments. It prevents compatible future
branches from repeating stage 1: 77,312 updates per reused base under this protocol.

Validation evidence is recorded in `week9_runs/shared_stage1_v1/`. The real-donor
adoption check is a tensor/provenance check, not a new accuracy measurement.

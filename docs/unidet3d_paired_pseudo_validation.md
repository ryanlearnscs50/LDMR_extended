# Full-data paired pseudo validation — October 14, 2026

**Validation correction (October 14):** Earlier host stage-transfer claims are
withdrawn. Stage expansion lost sparse-layer version metadata, and the loader
skipped incompatible backbone tensors while continuing training. Saved-file
comparisons did not check the loaded model. This affects the historical host
multi-stage and paired-pseudo evidence below; metrics remain recorded observations,
but do not validate correct incremental weight transfer. The maintained code now
preserves module metadata and checks every loaded tensor before training. See
[checkpoint-loading correction](results/unidet3d_checkpoint_loading.json).

The paired stage-2 run completed and its recovered audits passed. Pseudo replay
improved mAP@0.25 by **3.523 percentage points** in this single-seed comparison,
with better old-class AP and lower new-class AP. This is two-stage evidence,
not a completed full-LDMR port or a multi-seed accuracy result.

| Final stage-2 metric (%) | Object replay control | Object replay + pseudo |
|---|---:|---:|
| mAP@0.25, all 14 seen classes | 6.356 | 9.879 |
| mAP@0.50, all 14 seen classes | 0.818 | 2.837 |
| Old seven classes, AP@0.25 mean | 3.465 | 12.462 |
| New seven classes, AP@0.25 mean | 9.247 | 7.296 |

Both arms used the original ScanNet-35 S5 protocol, seed 200, eight epochs per
stage, box/distance targets, batch size one and the same stage-1 checkpoint.
Stage 2 contains 886 eligible natural training scenes from the original full
training split; validation uses all 312 scenes. The shared stage-1 model reached
19.685% mAP@0.25 over seven classes. Replay exports use 20 objects per class and
a maximum budget of 700. Both arms use the same crop bank.

The teacher supplied 30,577 accepted boxes across 884 of 886 training scenes
after confidence/NMS/visible-GT filtering, before augmentation. These are artifact
counts, not per-epoch observations at the loss. Adding pseudo boxes also changes
the occupied geometry used by collision-aware object insertion. Thus the result
compares the complete pseudo policies; it does not isolate supervision while
holding every pasted object and stochastic trajectory fixed.

The original detached supervisor failed after successful training because its
audit loaded MMEngine custom detector imports while reading configuration.
The recovered audit disables those imports. All original scripts, status and
failure logs remain intact; training and archived sources were unchanged.

Verification covers all 16 saved stage-2 model/optimizer checkpoints, exact
stage transfer and branch initialization, eight complete validation records per
arm, finite scalar histories, archived source/input hashes and pseudo provenance.
The shared stage-1 checkpoint/metric audits also passed. A new maintained config
audit compares every resolved configuration field, allowing only output and
initialization paths, pseudo metadata and the aligned pseudo merge transform.
Checkpoint tensor equality remains a separate required check.

Run the configuration check with the isolated host interpreter:

```bash
python /path/to/repo/adapters/tools/audit_paired_configs.py \
  --control /path/to/control/resolved_stage.py \
  --pseudo /path/to/pseudo/resolved_stage.py \
  --output /path/to/new-config-audit.json
```

Portable numbers and evidence digests are in
[the result JSON](results/unidet3d_paired_pseudo.json). Local complete artifacts
are under `week5_audit/paired_pseudo_20261014/`; `recovery_status.json` is the
authoritative recovery outcome, while `status.json` preserves the original
supervisor failure. LD measurement, Design-2/reviewing, full-method matched
accuracy, exact within-stage resume and distributed validation remain open.

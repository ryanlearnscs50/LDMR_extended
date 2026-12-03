# Class incremental detection research snapshot

Research week: **October 26–30, 2026**, Asia/Singapore. Updated **October 30** from completed result evidence. The original **October 29, 07:11:56 SGT** archive remains unchanged; the new evidence is archived separately in `research_update_20261030`.

This week focused on measuring how well 3D detectors retain old object classes while learning new ones in three or five stages. The main progress was completing two three-stage LDMR experiments and a five-stage fine-tuning control, then reusing a verified base checkpoint for a pseudo-labeling comparison. The completed ScanNet control shows substantial forgetting without LDMR. Work also corrected the SUN training schedule and recovered its completed base without retraining, but the continued SUN experiment failed during stage-2 validation. The ScanNet pseudo-labeling experiment has now completed and passed final audits, completing the FT/pseudo/LDMR comparison.

## Scope and chronology

The workspace record `WEEK_7_ENVIRONMENT_NOTES.md`, opening section, explicitly dates kickoff to October 26. October 26 established class-first S3/S5 runs; October 27 added base reuse and TR3D S3 coverage; October 28 completed controls, corrected SUN exposure and recovered its base; October 29 exposed the SUN validation failure; ScanNet pseudo completed later that day. October 30 reconciles that result into the published documentation.

The original implementation snapshot's preceding commit was `ab67f3d7a3e6e98c6f66182832bb37e8656cceaa` (July 17). There are no commits delimiting this research week. Consequently, this snapshot commit also preserves accumulated earlier implementation work: object-memory support, evaluation fixes, dataset adapters, installation profiles and tests. These are not all new this week. The [change inventory](results/research_snapshot_20261029/change_inventory.json) records file hashes and modification times; timestamps alone cannot establish authorship dates. Earlier results below are explicitly marked as context.

## Work completed

- **Completed class experiments and result checks.** UniDet3D ScanNet35 S3 LDMR and TR3D SUN40 S3 LDMR now have final result evidence. ScanNet35 S5 fine-tuning and pseudo-only both completed using the historical seven-class base. The [result records](#results-and-findings) identify the exact outputs; [class result validation](../adapters/ldmr_unidet3d/class_results.py) defines the admission contract.
- **Added verified base reuse for FT and pseudo branches.** [base_import.py](../adapters/ldmr_unidet3d/base_import.py) and [run_sequence.py](../adapters/tools/run_sequence.py) check compatibility and provenance before importing stage 1, then use fresh incremental optimizers. This avoids repeating compatible base training. [Shared ScanNet base branches](researcher_handoff.md#shared-scannet-base-branches-october-27-2026) documents the supported scope and restrictions.
- **Corrected SUN stage exposure.** [stage_schedule.py](../adapters/ldmr_unidet3d/stage_schedule.py), [recipes.py](../adapters/ldmr_unidet3d/recipes.py) and [schedule tests](../tests/test_unidet3d_stage_schedule.py) carry the SUN S5 schedule of 75/30/30/15/15 full passes through training and audits. The earlier uniform-180-pass SUN experiment was superseded before this snapshot. UniDet3D retains its native optimizer, detector and geometry grouping; this is not complete TR3D recipe parity.
- **Recovered failed post-training SUN collection.** [generate_pseudo.py](../adapters/tools/generate_pseudo.py) contains the inference repair; [recovered_base.py](../adapters/ldmr_unidet3d/recovered_base.py), [sequence.py](../adapters/ldmr_unidet3d/sequence.py), and the [checkpoint](../adapters/tools/audit_checkpoints.py) and [metric](../adapters/tools/audit_metrics.py) auditors preserve the failed original wrapper and separately verified recovery. Six learning-dynamics sweeps and bank export recovered the 75-pass base. The recovery enables continuation without claiming that the original command succeeded.
- **Added validation coverage and retention analysis.** The archived [recovery test log](results/research_snapshot_20261029/recovery_tests.log), lines 1–4, records **177 passing tests** from the earlier implementation session. [Stage comparisons](results/research_snapshot_20261029/stage_comparison.csv) separate the common base from later forgetting. These are historical checks; no training or GPU validation was launched for this documentation snapshot.

## Results and findings

AP25/AP50 are mean average precision percentages at IoU 0.25/0.50. S3/S5 mean three/five increments in the recorded protocol. These are local single-seed results, not a claim of published-number parity or statistical significance.

| Experiment | Seed | AP25 | AP50 | Status and evidence |
| --- | --- | ---: | ---: | --- |
| UniDet3D ScanNet35 S3 LDMR | 201 | 40.5789 | 25.6892 | New completed result; [receipt, `final_metrics`](results/research_snapshot_20261029/scannet_s3_result.json) |
| TR3D SUN40 S3 LDMR | 200 | 27.9677 | 17.2959 | New completed and admitted result; [evaluation receipt](results/research_snapshot_20261029/tr3d_sun_s3_result.json), [scores CSV](results/research_snapshot_20261029/recorded_results.csv), final two rows |
| UniDet3D ScanNet35 S5 fine-tuning | 201 | 6.7842 | 5.2373 | New completed result using shared base; [receipt, `final_metrics` and `shared_base`](results/research_snapshot_20261029/scannet_s5_ft_result.json) |
| UniDet3D ScanNet35 S5 pseudo-only | 201 | 36.0918 | 21.6427 | Newly completed since original cutoff; [sealed receipt](results/research_update_20261030/scannet_s5_pseudo_result.json) |
| UniDet3D ScanNet35 S5 LDMR | 201 | 38.8157 | 24.9411 | Earlier completed context; [scores CSV](results/research_snapshot_20261029/recorded_results.csv), lines 4–5 |
| TR3D SUN40 S5 LDMR | 200 | 23.9048 | 14.1081 | Earlier completed context; [scores CSV](results/research_snapshot_20261029/recorded_results.csv), lines 2–3 |

The ScanNet S5 branches share stage-1 AP25/AP50 of **51.8990/36.3073**. At stage 5, fine-tuning is **32.0315/19.7038 percentage points below LDMR**. This is strong observed forgetting in this control. It does not isolate the contributions of replay, reviewing and pseudo labels, and historical source versions differ. Pseudo-only now reaches **36.0918/21.6427**, improving over FT by **29.3076/16.4054** points; LDMR exceeds pseudo-only by **2.7239/3.2983** points. The pseudo control retains much more accuracy than FT, while this single seed does not isolate replay from reviewing. Source: [stage comparison CSV](results/research_snapshot_20261029/stage_comparison.csv), lines 2–3 and 10–11.

The completed [cohort comparison](results/research_update_20261030/three_method_cohorts.csv) gives final AP25 on the 28 earlier classes of **0.5576 / 38.3008 / 41.4174** for FT / pseudo / LDMR, and on the seven new classes **31.6907 / 27.2556 / 28.4092**. Thus the overall gain is associated with old-class retention; FT scores higher on the newest cohort. Aggregate headline numbers use the sealed receipts; per-class recomputation in the comparison differs only by floating-point rounding.

S3 and S5 use different class partitions and training exposures, so their final scores should not be interpreted as a controlled stage-count ablation. The TR3D training wrapper still says `training_exited_pending_review`; its separate evaluation/admission collector completed. The sealed evaluation record takes precedence over that historical wrapper label.

Earlier dataset-incremental context remains UniDet3D six-domain FT **27.5832/18.4401** and pseudo **31.0407/19.7294** final mean AP25/AP50. These are not new class-incremental results. The [scores CSV](results/research_snapshot_20261029/recorded_results.csv), `Avg` rows, preserves exact values and source paths. TR3D dataset FT training and final evaluation are complete (mean **29.8218/20.1867**); its measured New results are reportable despite pending internal registry admission. TR3D dataset pseudo failed at stage 3, and UniDet3D dataset LDMR failed its stage-1 audit. Those deferred failures are recorded in workspace `WEEK_6_DATASET_STATUS.md` and `WEEK_6_RESULTS.md`.

## Running work and unresolved failures

| Experiment | State at cutoff | Progress and expected output |
| --- | --- | --- |
| ScanNet35 S5 pseudo-only, seed 201 | **Complete and admitted** | All five stages complete; training, checkpoint/metric audits and sealing returned 0. Original queue says failed only because its post-result comparison returned 1. Replacement comparison completed; final score is in the results table above. |
| UniDet3D SUN40 S5 recovered LDMR, seed 201 | **Failed**, not currently training | Recovered 75-pass base; stage 2 reached epoch **15/30**, last logged training loss **3.5940**. Validation failed before completion with **“Too many open files.”** Stages 3–5 and final result are unavailable. |
| Boundary and comparison follow-ups | **Pseudo checks and replacement comparison complete** | All four pseudo boundaries passed; three-method comparison completed. SUN follow-up remains blocked by the failed stage. |

Current evidence: [pseudo queue](results/research_update_20261030/pseudo_queue.json), [sealed result](results/research_update_20261030/scannet_s5_pseudo_result.json), and [replacement comparison status](results/research_update_20261030/comparison_status.json). The original [run snapshot](results/research_snapshot_20261029/run_snapshot.json) and [SUN traceback](results/research_snapshot_20261029/sun_failure_excerpt.txt) remain historical evidence. SUN's file-descriptor failure has not been resolved; no new final SUN result was found.

No experiments were started, stopped or rerun for this documentation update.


## Next research priorities

1. Use the completed FT/pseudo/LDMR cohort comparison to choose targeted ablations and repeat seeds. Investigate the retention/new-class tradeoff, preserving the shared-base and source-version caveats.
2. Diagnose SUN validation's file-descriptor exhaustion and establish a verified recovery path from preserved evidence. Check resume compatibility before any continuation; avoid automatically retraining the base. Complete remaining stages and audits before reporting SUN host accuracy.
3. Keep S3/S5 class coverage central. Evaluate missing matched controls and repeat seeds where they answer a specific uncertainty; defer S10 and new long dataset queues.
4. Inspect the expected cross-domain class-incremental reference code when available, recording its revision and protocol before adapting it. Its arrival and compatibility remain unconfirmed.
5. Revisit dataset audit-context mismatch and TR3D numerical failure after the class comparisons, preserving their distinction from completed results.

These are proposed next steps, not newly launched jobs.

## Key files

| File and section | Why it matters |
| --- | --- |
| [Completed pseudo receipt](results/research_update_20261030/scannet_s5_pseudo_result.json) and [three-method cohorts](results/research_update_20261030/three_method_cohorts.csv) | Newly completed pseudo result and retention breakdown. |
| [Recorded scores](results/research_snapshot_20261029/recorded_results.csv), class rows and `Avg` rows | Exact metrics and original workspace sources. |
| [Stage comparison](results/research_snapshot_20261029/stage_comparison.csv), all five stages | Shows shared initialization and subsequent FT forgetting. |
| [Frozen run snapshot](results/research_snapshot_20261029/run_snapshot.json), `runs` / `followups` | Separates completed, running, failed and blocked work. |
| [SUN failure excerpt](results/research_snapshot_20261029/sun_failure_excerpt.txt), traceback | Identifies the actual validation failure and original log lines. |
| [Researcher guide](researcher_handoff.md), shared-base and recovery sections | Explains supported reuse, schedule correction and recovery provenance. |
| [Base import](../adapters/ldmr_unidet3d/base_import.py) and [recovered base](../adapters/ldmr_unidet3d/recovered_base.py), validation functions | Defines which saved bases can be reused safely. |
| [Reference methods](reference_methods.md), training exposure and implementation differences | Keeps detector, schedule and memory comparisons interpretable. |

## Evidence and repository boundaries

The [October 30 provenance manifest](results/research_update_20261030/provenance.json) records the added evidence. The [original provenance manifest](results/research_snapshot_20261029/provenance.json) records copied artifact hashes and workspace origins. Receipts retain original absolute paths for traceability; checkpoints, raw datasets, frozen training sources and complete logs remain in the local workspace and are not bundled. Their absence from git means this compact archive supports review of recorded findings, not full independent re-execution of every audit.

The snapshot commit includes the accumulated maintained source, configurations, tests and research documentation, plus these compact results. Environments, checkpoints and active run directories are excluded. No experiment code or logic was edited while preparing it.

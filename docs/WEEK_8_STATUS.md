# Week 8 implementation and results

Snapshot: November 5, 2026. The [Week 8 report](https://github.com/ryanlearnscs50/sunrgbd-exploration/blob/39c88df834f73e5d51404cc80409ac59bcac4366/12_reusable_memory_codebase/validation/week8/README.md)
contains completed AP25/AP50 comparisons, initialization details, selected
evidence, and unresolved limitations. The [Week 7 report](WEEK_7_STATUS.md)
remains a dated historical record.

## Source map

| Capability | Implementation | Checks |
| --- | --- | --- |
| Matched SUN FT/pseudo and joint recipes | [recipes.py](../adapters/ldmr_unidet3d/recipes.py) | [recipe tests](../tests/test_unidet3d_campaign_recipes.py) |
| Verified shared-base experiments | [base_import.py](../adapters/ldmr_unidet3d/base_import.py) | [base-import tests](../tests/test_unidet3d_base_import.py) |
| SUN completed-prefix continuation | [recovered_continuation.py](../adapters/ldmr_unidet3d/recovered_continuation.py) | [continuation tests](../tests/test_unidet3d_recovered_continuation.py) |
| Dataset context and stage-one recovery | [dataset_context_recovery.py](../adapters/ldmr_unidet3d/dataset_context_recovery.py), [dataset_stage1_import.py](../adapters/ldmr_unidet3d/dataset_stage1_import.py) | [context tests](../tests/test_dataset_context_recovery.py), [stage-one tests](../tests/test_dataset_stage1_import.py) |
| Two-stage dataset import and sequencing | [dataset_prefix_import.py](../adapters/ldmr_unidet3d/dataset_prefix_import.py), [sequence CLI](../adapters/tools/run_dataset_ldmr_sequence.py) | [prefix tests](../tests/test_dataset_prefix_import.py) |
| Empty-target S3DIS replay | [dataset_transforms.py](../adapters/ldmr_unidet3d/dataset_transforms.py), [replay host](../adapters/ldmr_unidet3d/dataset_replay_host.py) | [native pipeline tests](../adapters/tests/test_s3dis_replay_empty.py) |
| Opt-in local exponential backward and strict updates | [zero_gradient_exp.py](../mmdet3d/models/utils/zero_gradient_exp.py), [finite_optimizer.py](../adapters/ldmr_tr3d/finite_optimizer.py) | [gradient tests](../tests/test_zero_gradient_exp.py), [optimizer tests](../tests/test_tr3d_finite_optimizer.py) |

The prefix importer is deliberately narrow: it validates the audited two-stage
UniDet3D run and the reviewed S3DIS source repair. It is not a generic arbitrary
checkpoint resume mechanism. It requires a pinned recovery receipt plus original
artifacts; paths embedded in example evidence must be recreated for another
machine. Later stages start fresh optimizers.

The numerical repair is disabled by default. Its bounded GPU diagnostic passed;
full repaired six-domain training and final accuracy remain pending. S3DIS repair
has actual CPU pipeline coverage, but its full GPU continuation remains queued.

## Validation

[Publication checks](https://github.com/ryanlearnscs50/sunrgbd-exploration/blob/39c88df834f73e5d51404cc80409ac59bcac4366/12_reusable_memory_codebase/WEEK_8_EXPORT_CHECKS.json) identify the tested export
and distinguish test execution from training results. The
[source manifest](https://github.com/ryanlearnscs50/sunrgbd-exploration/blob/39c88df834f73e5d51404cc80409ac59bcac4366/12_reusable_memory_codebase/SOURCE_MANIFEST.json) hashes every published codebase
file. It includes the maintained working-tree changes at the cutoff, not only
the last source-repository commit.

Use the [dataset guide](dataset_incremental.md) for protocol distinctions and
the [environment guide](../adapters/environment/README.md) for the separate
legacy and native runtimes. GPU jobs execute from frozen snapshots, so this
publication does not alter running experiments.

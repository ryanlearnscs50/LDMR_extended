"""Compare the maintained configs to the pinned builders, not hand-written recipes."""
import os
from copy import deepcopy
from pathlib import Path
import pytest
from ldmr_cdcil.configuration import activate, training_config, evaluation_config
from ldmr_cdcil.contract import ORDER, stage_spec

UPSTREAM = Path(os.environ.get('LDMR_UNIDET3D_UPSTREAM', str(Path(__file__).resolve().parents[2]/'week6_runs/upstream_20261020')))
ROOTS = {domain: '/tmp/native/'+domain for domain in ORDER}


def normalize_loader(loader, *, stage, training=False):
    loader = deepcopy(loader)
    for key in ('num_workers', 'persistent_workers', 'batch_size'):
        loader.pop(key, None)
    for entry in loader['dataset']['datasets']:
        entry.pop('data_root')
        if training and stage == 3:
            # The sole semantic wrapper repairs the upstream empty-target crash.
            entry.pop('filter_empty_gt', None)
            for transform in entry['pipeline']:
                if transform['type'] == 'DatasetReplayS3DISMapping':
                    transform['type'] = 'PointDetClassMappingS3DIS'
    return loader


@pytest.mark.parametrize('stage', range(1, 7))
def test_training_matches_pinned_reference_except_declared_local_adaptations(stage):
    activate(UPSTREAM)
    from incremental.config_builders import build_stage_train_cfg
    spec = stage_spec(stage)
    reference = build_stage_train_cfg(stage, 'finetune', 0, spec['epochs'], 32,
                                     label_visibility='all_current', sched='EOPT')
    actual = training_config(stage, ROOTS, '/tmp/parity', '/tmp/backbone.pth',
                             previous='/tmp/expanded.pth' if stage > 1 else None)
    for key in ('model', 'optim_wrapper', 'param_scheduler', 'train_cfg',
                'default_hooks', 'randomness', 'model_wrapper_cfg'):
        assert actual[key] == reference[key], key
    for split in ('train', 'val', 'test'):
        assert normalize_loader(actual[split+'_dataloader'], stage=stage, training=split=='train') == normalize_loader(
            reference[split+'_dataloader'], stage=stage, training=split=='train')
    assert actual.train_dataloader.batch_size == 4
    assert actual.val_dataloader.batch_size == actual.test_dataloader.batch_size == 1
    assert actual.resume is False and actual.launcher == 'pytorch'
    if stage == 3:
        assert all(e.filter_empty_gt is False for e in actual.train_dataloader.dataset.datasets)


@pytest.mark.parametrize('stage', range(1, 7))
def test_evaluation_matches_actual_unified_uniform_reference(stage):
    activate(UPSTREAM)
    from incremental.config_builders import build_eval_cfg
    reference = build_eval_cfg(stage, task_id_mode='unified', geometry='uniform', pooled=True)
    actual = evaluation_config(stage, ROOTS, '/tmp/parity_eval', '/tmp/final.pth')
    for key in ('model', 'test_evaluator', 'test_cfg'):
        assert actual[key] == reference[key], key
    assert normalize_loader(actual.test_dataloader, stage=stage) == normalize_loader(reference.test_dataloader, stage=stage)
    assert actual.test_dataloader.batch_size == 1

from collections import OrderedDict
from copy import deepcopy
import numpy as np
import pytest
import torch
from ldmr_cdcil.contract import ORDER, manifest, stage_spec
from ldmr_cdcil.contexts import (prediction_context, prediction_to_stage,
    replay_context, replay_to_stage)
from ldmr_cdcil.method_inference import teacher_model_config, select_pseudo, strip_teacher


@pytest.mark.parametrize('stage', range(2, 7))
def test_teacher_routes_unseen_domain_without_native_slice(stage):
    model, ctx = teacher_model_config(stage)
    old = stage_spec(stage - 1)['classes']
    assert model.decoder.datasets == [ORDER[stage - 1]]
    assert model.decoder.datasets_classes == [old]
    assert model.use_superpoints == [False]
    assert model.fast_nms == [True]
    assert model.test_cfg.iou_thr == [.5]
    mapped = prediction_to_stage(np.arange(len(old)), ctx, ORDER[stage - 1], stage)
    assert [stage_spec(stage)['classes'][i] for i in mapped] == old


@pytest.mark.parametrize('stage', range(2, 7))
def test_pseudo_excludes_current_annotations_and_maps_old_names(stage):
    _, ctx = teacher_model_config(stage)
    n = len(ctx['source_classes'])
    boxes = np.array([[10*i, 0, 0, 1, 1, 1] for i in range(n)], dtype=np.float32)
    record = dict(boxes=boxes, labels=np.arange(n), scores=np.ones(n))
    before = deepcopy(record)
    out = select_pseudo(record, np.empty((0, 6)), ctx, stage)
    current = set(manifest()['datasets_classes'][ORDER[stage-1]])
    assert {stage_spec(stage)['classes'][i] for i in out['labels']} == set(ctx['source_classes']) - current
    for key in record:
        np.testing.assert_array_equal(record[key], before[key])
    # Every overlapping GT instance must suppress pseudo supervision regardless
    # of its class; current GT is complete, not just newly introduced classes.
    out2 = select_pseudo(record, boxes, ctx, stage)
    assert len(out2['labels']) == 0


@pytest.mark.parametrize('target', range(2, 7))
def test_replay_native_and_saved_revealed_spaces(target):
    for saved in range(1, target):
        for dataset in ORDER[:saved]:
            for space in ('native', 'revealed'):
                ctx = replay_context(dataset, saved, space)
                labels = np.arange(len(ctx['source_classes']))
                out = replay_to_stage(labels, ctx, target)
                assert [stage_spec(target)['classes'][i] for i in out] == ctx['source_classes']


def test_context_rejects_historical_or_ambiguous_labels():
    ctx = prediction_context(2, ['s3dis'])
    for key, value in [('protocol_id', 'historical'), ('source_classes', list(reversed(ctx['source_classes'])))]:
        bad = deepcopy(ctx); bad[key] = value
        with pytest.raises(ValueError): prediction_to_stage(np.array([0]), bad, 's3dis', 3)
    with pytest.raises(ValueError): prediction_to_stage(np.array([0]), ctx, 'arkitscenes', 3)
    with pytest.raises(ValueError): prediction_to_stage(np.array([0]), ctx, 's3dis', 1)
    with pytest.raises(ValueError): teacher_model_config(1)
    with pytest.raises(ValueError): replay_to_stage(np.array([0]), replay_context('scannet', 2), 2)
    with pytest.raises(ValueError): replay_context('scannetpp', 2)
    with pytest.raises(ValueError): select_pseudo(dict(boxes=[], labels=[], scores=[]), np.empty((0,6)), ctx, 4)


def test_teacher_strip_preserves_sparse_metadata_and_original(tmp_path):
    state = OrderedDict([('backbone.weight', torch.ones(2)), ('teacher.backbone.weight', torch.zeros(2))])
    state._metadata = OrderedDict([('', {'version': 1}), ('backbone', {'version': 2}), ('teacher', {}), ('teacher.backbone', {'version': 2})])
    checkpoint = dict(state_dict=state, meta={'cdcil_stage': 2})
    result = strip_teacher(checkpoint)
    assert list(result['state_dict']) == ['backbone.weight']
    assert list(result['state_dict']._metadata) == ['', 'backbone']
    assert 'teacher.backbone.weight' in state
    path = tmp_path/'student.pth'; torch.save(result, path)
    loaded = torch.load(path)['state_dict']
    assert loaded._metadata['backbone'] == {'version': 2}
    assert torch.equal(loaded['backbone.weight'], state['backbone.weight'])


@pytest.mark.parametrize('stage', range(2, 7))
def test_replay_decoder_slices_match_target_indices_and_native_geometry(stage):
    from ldmr_cdcil.replay import replay_training_model_config
    from incremental.config_builders import load_joint_cfg, dataset_registry
    reg = dataset_registry(load_joint_cfg())
    model = replay_training_model_config(stage)
    assert model.decoder.datasets == list(ORDER[:stage])
    assert model.decoder.datasets_classes == [stage_spec(stage)['classes']] * stage
    for i, name in enumerate(ORDER[:stage]):
        for field in ('bbox_by_mask', 'target_by_distance', 'use_superpoints', 'fast_nms'):
            assert model[field][i] == reg[name][field]
        assert model.decoder.angles[i] == reg[name]['angles']
        assert model.criterion.topk[i] == reg[name]['topk']
        assert model.criterion.datasets_weights[i] == reg[name]['dataset_weight']


@pytest.mark.parametrize('tensor', [False, True])
def test_replay_pipeline_preserves_targets_and_rejects_double_mapping(tensor):
    from ldmr_cdcil.replay import CDCILReplayTargets
    context = replay_context('arkitscenes', 2, 'native')
    labels = np.arange(len(context['source_classes']))
    boxes = np.ones((len(labels), 7)); masks = torch.ones(len(labels), 4)
    results = dict(lidar_path='/data/arkitscenes/scene.bin',
                   gt_labels_3d=torch.as_tensor(labels) if tensor else labels,
                   gt_bboxes_3d=boxes, gt_sp_masks=masks)
    transform = CDCILReplayTargets(context, 3)
    out = transform(results)
    assert out['gt_bboxes_3d'] is boxes and out['gt_sp_masks'] is masks
    assert [stage_spec(3)['classes'][int(i)] for i in out['gt_labels_3d']] == context['source_classes']
    assert isinstance(out['gt_labels_3d'], torch.Tensor) == tensor
    with pytest.raises(ValueError): transform(out)
    with pytest.raises(ValueError): transform(dict(lidar_path='/data/scannet/scene.bin', gt_labels_3d=labels))
    with pytest.raises(ValueError): transform(dict(lidar_path='/data/arkitscenes/scene.bin', gt_labels_3d=labels, gt_bboxes_3d=boxes[:1]))


def test_empty_replay_keeps_background_scene():
    from ldmr_cdcil.replay import CDCILReplayTargets
    out = CDCILReplayTargets(replay_context('s3dis', 3), 4)(dict(
        lidar_path='/data/s3dis/empty.bin', gt_labels_3d=np.empty(0, dtype=np.int64),
        gt_bboxes_3d=np.empty((0, 6)), gt_sp_masks=np.empty((0, 4))))
    assert out['gt_labels_3d'].shape == (0,)
    assert out['gt_bboxes_3d'].shape == (0, 6)

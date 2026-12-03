from copy import deepcopy
from pathlib import Path
import json
import numpy as np
import pytest
import torch
from ldmr_cdcil.contract import manifest, stage_spec
from ldmr_cdcil.contexts import prediction_context
from ldmr_cdcil.pseudo_artifact import write, load
from ldmr_cdcil.preflight import sha256


@pytest.fixture
def artifact(tmp_path):
    root = tmp_path/'arkitscenes'; root.mkdir()
    point = root/'scene.bin'; point.write_bytes(b'points')
    sp = root/'sp.bin'; sp.write_bytes(b'superpoints')
    annotation = root/'train.pkl'; annotation.write_bytes(b'fixture annotation')
    source = root/'source.py'; source.write_text('# fixture source\n')
    config = root/'teacher.py'; config.write_text('# fixture config\n')
    ckpt = root/'teacher.pth'
    torch.save(dict(state_dict={'decoder.outs_cls.2.weight': torch.zeros(19, 4)}, meta={}), ckpt)
    old = stage_spec(1)['classes']; current = manifest()['datasets_classes']['arkitscenes']
    eligible = next(n for n in old if n not in current)
    annotated = next(n for n in old if n in current)
    record = dict(boxes=[[0,0,0,1,1,1], [10,0,0,1,1,1], [20,0,0,1,1,1]],
                  labels=[old.index(eligible), old.index(eligible), old.index(annotated)], scores=[1.,1.,1.])
    path = root/'pseudo.json'
    args = dict(path=path, stage=2, predictions={str(point):record}, expected_points=[point],
                checkpoint=ckpt, teacher_config=config, annotations=[annotation],
                superpoints=[sp], sources=[source], analysis_only=True)
    digest = write(**args)
    opts = dict(path=str(path), artifact_sha256=digest, stage=2,
                expected_points=[str(point)], teacher_sha256=sha256(ckpt), allow_diagnostic=True)
    return args, opts, eligible, annotated


def read(opts, **overrides):
    opts = dict(opts, **overrides)
    opts['digest'] = opts.pop('artifact_sha256')
    return load(**opts)


def test_artifact_roundtrip_and_missing_coverage(artifact):
    args, opts, _, _ = artifact
    assert len(read(opts)['predictions']) == 1
    with pytest.raises(ValueError, match='diagnostic'): read(opts, allow_diagnostic=False)
    with pytest.raises(ValueError): read(opts, expected_points=[])
    with pytest.raises(ValueError): read(opts, teacher_sha256='0'*64)
    with pytest.raises(ValueError): read(opts, expected_points=opts['expected_points']*2)
    args['expected_points'][0].write_bytes(b'changed geometry')
    with pytest.raises(ValueError, match='points changed'): read(opts)


def test_checkpoint_and_artifact_rejection(artifact):
    args, opts, _, _ = artifact
    args = dict(args, path=Path(args['path']).with_name('new.json'), analysis_only=False)
    with pytest.raises(ValueError, match='completed'): write(**args)
    path = Path(opts['path']); path.write_text(path.read_text()+' ')
    with pytest.raises(ValueError, match='changed'): read(opts)


def test_empty_prediction_record_is_required_and_valid(artifact):
    args, _, _, _ = artifact
    args = dict(args, path=Path(args['path']).with_name('empty.json'), predictions={str(args['expected_points'][0]):dict(boxes=[],labels=[],scores=[])})
    write(**args)
    args['path'] = args['path'].with_name('missing.json'); args['predictions'] = {}
    with pytest.raises(ValueError, match='cover exactly'): write(**args)


@pytest.mark.parametrize('with_yaw', [False, True])
def test_merge_keeps_all_current_gt_and_filters_pseudo(artifact, with_yaw):
    from mmdet3d.structures import DepthInstance3DBoxes
    from ldmr_cdcil.pseudo_targets import CDCILMergePseudoBoxes
    args, opts, eligible, annotated = artifact
    rows = [[0,0,0,1,1,1], [30,0,0,2,2,2]]
    if with_yaw: rows = [r+[.3] for r in rows]
    boxes = DepthInstance3DBoxes(torch.tensor(rows, dtype=torch.float32), box_dim=7 if with_yaw else 6,
                                 with_yaw=with_yaw, origin=(.5,.5,.5))
    old_tensor = boxes.tensor.clone()
    labels = np.array([stage_spec(2)['classes'].index(annotated)]*2)
    result = dict(lidar_path=str(args['expected_points'][0]), gt_bboxes_3d=boxes, gt_labels_3d=labels)
    transform = CDCILMergePseudoBoxes(**opts)
    out = transform(result)
    assert out['cdcil_pseudo_count'] == 1
    assert torch.equal(out['gt_bboxes_3d'].tensor[:2], old_tensor)
    np.testing.assert_array_equal(out['gt_labels_3d'][:2], labels)
    assert out['gt_labels_3d'][2] == stage_spec(2)['classes'].index(eligible)
    assert out['gt_bboxes_3d'].with_yaw == with_yaw
    assert torch.allclose(out['gt_bboxes_3d'].gravity_center[2], torch.tensor([10.,0.,0.]))
    with pytest.raises(ValueError, match='twice'): transform(out)


@pytest.mark.parametrize('stage', [2, 4, 5, 6])
def test_reference_box_pipeline_insertion(stage):
    from incremental.config_builders import load_joint_cfg, dataset_registry, stage_train_entries
    from ldmr_cdcil.pseudo_targets import box_pseudo_pipeline
    reg = dataset_registry(load_joint_cfg()); name = stage_spec(stage)['dataset']
    for entry in stage_train_entries(reg, name, stage):
        original = deepcopy(entry['pipeline'])
        out = box_pseudo_pipeline(original, dict(stage=stage), bbox_by_mask=reg[name]['bbox_by_mask'])
        i = next(i for i,s in enumerate(out) if s['type']=='CDCILMergePseudoBoxes')
        assert out[i-1]['type'] == 'RemapToRevealedClasses'
        assert out[i-2]['type'] == 'LoadAnnotations3D_'
        assert [s for s in out if s['type'] != 'CDCILMergePseudoBoxes'] == original


def test_mask_pipeline_is_not_silently_changed():
    from ldmr_cdcil.pseudo_targets import box_pseudo_pipeline
    with pytest.raises(ValueError, match='overwrite'):
        box_pseudo_pipeline([], dict(stage=3), bbox_by_mask=True)

"""Exercise chained native-export crops without opening a model or GPU."""
import json
import pickle

import numpy as np
import pytest

from ldmr_unidet3d.dataset_protocol import DATASET_ORDER, DatasetIncrementalProtocol
from ldmr_unidet3d.dataset_objects import publish_bank, load_bank, place_objects
from ldmr_unidet3d.sequence import sha256


def test_native_exports_carry_geometry_to_each_domain(tmp_path):
    protocol = DatasetIncrementalProtocol({d: [d] for d in DATASET_ORDER})
    exports = {}
    for domain in DATASET_ORDER:
        alignment = np.eye(4)
        if domain == 'scannet':
            alignment[:3, 3] = [2, 0, -1]
        points = np.ones((24, 6), np.float32)
        points[:, 3:] = 1 if domain == 'arkitscenes' else 255
        path = tmp_path / (domain + '.bin')
        points.tofile(path)
        box = np.array([[*(points[0, :3] + alignment[:3, 3]), 1, .3, 1, .73]])
        record = dict(sample_idx=domain, dataset=domain, lidar_points=dict(lidar_path=str(path)),
                      annos=dict(gt_boxes_upright_depth=box, axis_align_matrix=alignment,
                                 **{'class': np.asarray(protocol.local_to_global[domain])}))
        ann = tmp_path / (domain + '.pkl')
        ann.write_bytes(pickle.dumps(dict(format_version=1, dataset=domain, split='train',
            dataset_classes=protocol.classes, global_classes=protocol.global_classes,
            protocol_id=protocol.identity, annotations_sha256={str(path): sha256(path)}, records=[record])))
        exports[domain] = dict(train=str(ann))
    manifest = tmp_path / 'exports.json'
    manifest.write_text(json.dumps(exports))
    bank = None
    for stage in range(1, 7):
        if bank:
            restored = load_bank(bank, stage-1)
            assert [c['stage'] for c in restored['crops']] == list(range(1, stage))
            target = DATASET_ORDER[stage-1]
            carrier = np.zeros((2, 6), np.float32)
            carrier[1, :2] = [2., 3.]
            inserted = place_objects(carrier, np.empty((0, 7)), restored['crops'],
                protocol.seen_classes(stage), rng=np.random.RandomState(2), probability=1,
                max_objects=1, target_domain=target)
            points, box, label = inserted[0]
            assert protocol.seen_classes(stage)[label] in DATASET_ORDER[:stage-1]
            np.testing.assert_allclose(points[:, :3], np.tile(box[:3], (24, 1)))
            assert np.all(points[:, 3:] == (1 if target == 'arkitscenes' else 255))
        bank = publish_bank(manifest, stage, tmp_path / f'bank{stage}.pkl', previous=bank)
    with pytest.raises(ValueError, match='another stage'):
        load_bank(bank, 1)


def test_rotated_footprint_stays_in_carrier_even_with_jitter():
    from ldmr_unidet3d.dataset_pseudo import aabb_envelopes
    carrier = np.zeros((2, 6), np.float32)
    carrier[1, :2] = [1, 2]
    crop = dict(class_name='chair', points=np.zeros((24, 6), np.float32),
                bbox=np.array([0, 0, 0, 1.8, .9, .5, 0.], np.float32))
    def draw(seed):
        return place_objects(carrier, np.empty((0, 7)), [crop], ['chair'],
                             probability=1, max_objects=1, rng=np.random.RandomState(seed))
    assert draw(0) == []
    crop['bbox'][6] = np.pi / 2
    for seed in range(8):
        _, box, _ = draw(seed)[0]
        half = aabb_envelopes(box[None])[0, 3:5] / 2
        assert np.all(box[:2] - half >= -1e-6)
        assert np.all(box[:2] + half <= carrier[1, :2] + 1e-6)


def test_nonfinite_features_cannot_enter_replay(tmp_path):
    protocol = DatasetIncrementalProtocol({d: ['table'] for d in DATASET_ORDER})
    points_file = tmp_path / 'points.bin'
    points = np.zeros((20, 6), np.float32)
    points[0, 4] = np.nan
    points.tofile(points_file)
    row = dict(sample_idx='scene', dataset='scannet', lidar_points=dict(lidar_path=points_file),
               annos=dict(axis_align_matrix=np.eye(4), gt_boxes_upright_depth=[[0, 0, 0, 1, 1, 1]],
                          **{'class': np.asarray([0])}))
    export = tmp_path / 'source.pkl'
    export.write_bytes(pickle.dumps(dict(format_version=1, split='train', dataset='scannet',
        dataset_classes=protocol.classes, protocol_id=protocol.identity, global_classes=protocol.global_classes,
        annotations_sha256={str(points_file): sha256(points_file)}, records=[row])))
    manifest = tmp_path / 'exports.json'
    manifest.write_text(json.dumps({'scannet': {'train': str(export)}}))
    bank_path = tmp_path / 'bank.pkl'
    with pytest.raises(ValueError, match='nonfinite XYZRGB'):
        publish_bank(manifest, 1, bank_path)
    assert not bank_path.exists()

    # Pre-fix artifacts may have a valid digest despite carrying nonfinite features.
    bank_path.write_bytes(pickle.dumps(dict(version=1, stage=1, crops=[dict(stage=1, points=points)])))
    with pytest.raises(ValueError, match='nonfinite XYZRGB'):
        load_bank(dict(path=str(bank_path), stage=1, sha256=sha256(bank_path)), 1)

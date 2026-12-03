"""Native wrapper identity, worker propagation and original reviewing behavior."""
from copy import deepcopy
from types import SimpleNamespace

import pytest
from mmengine.dataset import BaseDataset
from mmdet3d.registry import DATASETS
from torch.utils.data import DataLoader
from ldmr_unidet3d.dataset_protocol import DATASET_ORDER, DatasetIncrementalProtocol
from ldmr_unidet3d.dataset_replay_host import DatasetLDMRReplayDataset, DatasetLDMRReviewSampler
from ldmr_unidet3d.dataset_learning_dynamics import dataset_review_weights, dataset_review_indices


@DATASETS.register_module()
class IncrementalReplayFixture(BaseDataset):
    def __init__(self, domain, replace=False, **kwargs):
        self.domain, self.replace = domain, replace
        super().__init__(serialize_data=False, **kwargs)

    def load_data_list(self):
        return [dict(lidar_points=dict(lidar_path=f'/fixture/{self.domain}/points/{i}.bin'))
                for i in range(3)]

    def prepare_data(self, index):
        if self.replace:
            index = (index + 1) % len(self)
        path = self.get_data_info(index)['lidar_points']['lidar_path']
        return dict(data_samples=SimpleNamespace(lidar_path=path))


def identity_collate(rows):
    return rows


def pool(**kwargs):
    classes = {d: ['chair', d] for d in DATASET_ORDER}
    protocol = DatasetIncrementalProtocol(classes)
    seats = [dict(scene_id=protocol.scene_key('scannet', '1.bin'), save_stage=1)]
    templates = [dict(type='IncrementalReplayFixture', domain=d)
                 for d in ('arkitscenes', 'scannet')]
    return DatasetLDMRReplayDataset(templates, classes, 2, seats, **kwargs)


def snapshots(dataset):
    p = dataset.protocol
    result = []
    for step in (0, 1):
        seats = []
        for row in dataset.ldmr_records:
            saved = row['replay_from_stage']
            tp = int((step == 0) if row['is_replay'] else (step == 1))
            stats = {str(cid): dict(tp=tp, fp=0, fn=1-tp, denom=1, gt_count=1,
                tp_count=tp, dt_count=tp, q=2*tp/(tp+1+1e-9), count=1)
                for cid in p.local_to_global[row['dataset']]}
            seats.append(dict(scene_id=row['sample_idx'], save_stage=saved, classes=stats))
        result.append(dict(version=1, protocol_id=p.identity, stage=2, step=step,
            checkpoint_sha256=str(step+1)*64, measurement_sha256='c'*64,
            iou_thr=.25, q_metric='f1', eps=1e-9, seats=seats))
    return result


def test_native_subset_and_persistent_workers_follow_updated_review_sampler():
    dataset = pool()
    assert len(dataset) == 4
    assert [r['is_replay'] for r in dataset.ldmr_records] == [False]*3+[True]
    assert dataset[3]['data_samples'].lidar_path.endswith('scannet/points/1.bin')
    sampler = DatasetLDMRReviewSampler(dataset, seed=200, shuffle=False)
    loader = DataLoader(dataset, sampler=sampler, batch_size=1, num_workers=2,
                        persistent_workers=True, collate_fn=identity_collate)
    def paths():
        return [batch[0]['data_samples'].lidar_path for batch in loader]
    original = paths()
    measured = snapshots(dataset)
    weights = dataset_review_weights(measured, dataset.protocol, [0,1])['weights_by_uid']
    expected, _ = dataset_review_indices(dataset.ldmr_records, weights,
        seed=200, stage=2, review_k=0)
    receipt = sampler.update_review(measured, [0,1], 0)
    assert receipt['indices'] == expected
    assert receipt['weights_by_uid'] == weights
    assert paths() == [dataset.ldmr_records[i]['lidar_path'] for i in expected]
    assert original[3] in paths()
    with pytest.raises(ValueError, match='exactly once'):
        sampler.update_review(measured, [0,1], 0)


def test_incomplete_measurements_do_not_mutate_sampler():
    dataset = pool()
    sampler = DatasetLDMRReviewSampler(dataset)
    bad = snapshots(dataset)
    bad[-1]['seats'].pop(0)
    with pytest.raises(ValueError, match='actual training pool'):
        sampler.update_review(bad, [0,1], 0)
    assert sampler.indices == list(range(4)) and sampler.review_k == -1
    sampler.update_review(snapshots(dataset), [0,1], 0)
    sampler.set_epoch(3)
    first = list(sampler)
    assert first == list(sampler)
    assert sorted(first) == sorted(sampler.indices)


def test_native_refetch_cannot_silently_replace_a_selected_scene():
    dataset = pool()
    dataset.datasets[-1].replace = True
    # A single-row replay subset cannot refetch another row; exercise current.
    dataset.datasets[0].replace = True
    with pytest.raises(ValueError, match='replaced'):
        dataset[0]


def test_missing_and_duplicate_replay_seats_are_rejected():
    dataset = pool()
    classes = dataset.protocol.classes
    sid = dataset.protocol.scene_key('scannet', 'missing.bin')
    templates = [dict(type='IncrementalReplayFixture',domain=d) for d in ('arkitscenes','scannet')]
    with pytest.raises(ValueError,match='missing requested'):
        DatasetLDMRReplayDataset(templates, classes, 2, [dict(scene_id=sid,save_stage=1)])
    seat = dict(scene_id=sid,save_stage=1)
    with pytest.raises(ValueError,match='duplicate'):
        DatasetLDMRReplayDataset(templates, classes, 2, [seat,deepcopy(seat)])
    with pytest.raises(ValueError,match='explicit replay'):
        DatasetLDMRReplayDataset(templates, classes, 2, [])

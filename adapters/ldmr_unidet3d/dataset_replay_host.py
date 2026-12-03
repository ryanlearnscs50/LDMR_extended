"""Native scene replay and original LDMR reviewing for dataset increments.

This supplies the native data/sampler boundary for full-data and explicitly
limited diagnostic online LDMR training.
"""
from copy import deepcopy
from pathlib import Path

import torch
from torch.utils.data import Sampler
from mmengine.dist import get_dist_info
from mmdet3d.registry import DATASETS, DATA_SAMPLERS
from unidet3d.concat_dataset import ConcatDataset_

from .dataset_protocol import DatasetIncrementalProtocol, native_dataset_from_path
from .dataset_learning_dynamics import dataset_review_weights, dataset_review_indices


@DATASETS.register_module()
class DatasetLDMRReplayDataset(ConcatDataset_):
    """Keep native pipelines and select only explicitly saved old-domain seats.

    Pass indexed native training dataset configs, current domain plus templates
    for every requested replay domain. Multiple S3DIS area files are supported.
    Pseudo transforms belong only to the current-domain templates; replay keeps
    its native saved visibility and domain-specific geometry/loss projection.
    """
    def __init__(self, datasets, classes, stage, replay_seats, current_scene_ids=None):
        self.protocol = DatasetIncrementalProtocol(classes)
        self.stage = stage
        current = self.protocol.current_dataset(stage)
        if current_scene_ids is not None:
            if (not isinstance(current_scene_ids, list) or not current_scene_ids
                    or any(not isinstance(s, str) for s in current_scene_ids)
                    or len(set(current_scene_ids)) != len(current_scene_ids)):
                raise ValueError('diagnostic current scene identities must be explicit and unique')
            current_scene_ids = set(current_scene_ids)
        requested = {}
        for seat in replay_seats:
            if (set(seat) != {'scene_id', 'save_stage'}
                    or type(seat['save_stage']) is not int
                    or not 1 <= seat['save_stage'] < stage):
                raise ValueError('invalid saved dataset replay seat')
            sid = seat['scene_id']
            if not isinstance(sid, str) or sid in requested:
                raise ValueError('duplicate or invalid dataset replay identity')
            requested[sid] = seat['save_stage']
        if (stage == 1 and requested) or (stage > 1 and not requested):
            raise ValueError('later dataset LDMR stages need explicit replay seats')
        children, records, found, observed = [], [], set(), set()
        for template in datasets:
            item = deepcopy(template)
            # These indexed loaders preserve the original native transforms but
            # do not randomize the sampler-selected __getitem__ index.
            if not item.get('type', '').startswith('Incremental'):
                raise ValueError('dataset replay requires indexed native loaders')
            if 'indices' in item or 'partition' in item:
                raise ValueError('supply full native training templates before replay selection')
            if item['type'] == 'IncrementalS3DIS':
                # Empty native targets are valid sampler seats. Do not let
                # Det3DDataset replace them before pseudo targets are merged.
                item['filter_empty_gt'] = False
                for transform in item.get('pipeline', []):
                    if transform['type'] == 'PointDetClassMappingS3DIS':
                        transform['type'] = 'DatasetReplayS3DISMapping'
            child = DATASETS.build(item)
            if child.test_mode:
                raise ValueError('validation datasets cannot supply replay training seats')
            indices, selected = [], []
            for index in range(len(child)):
                info = child.get_data_info(index)
                path = info['lidar_points']['lidar_path']
                domain = native_dataset_from_path(path)
                if domain not in self.protocol.seen_datasets(stage):
                    raise ValueError('future-domain templates cannot supply replay training')
                sid = self.protocol.scene_key(domain, Path(path).name)
                if sid in observed:
                    raise ValueError('duplicate scene across native training templates')
                observed.add(sid)
                if domain == current:
                    if current_scene_ids is not None and sid not in current_scene_ids:
                        continue
                    saved = stage
                elif sid in requested:
                    saved = requested[sid]
                    if domain != self.protocol.current_dataset(saved):
                        raise ValueError('saved replay domain differs from native training scene')
                    if any(t['type'] == 'DatasetMergePseudoBoxes' for t in item.get('pipeline', [])):
                        raise ValueError('saved replay must retain native supervision without current pseudo labels')
                    found.add(sid)
                else:
                    continue
                indices.append(index)
                selected.append(dict(sample_idx=sid, dataset=domain,
                    is_replay=saved < stage, replay_from_stage=saved,
                    lidar_path=path))
            if indices:
                # Each child was freshly built and is owned by this wrapper.
                # In-place subsetting retains native transform objects; copying
                # S3DIS pipelines can corrupt their dataset-bound transforms.
                child.get_subset_(indices)
                children.append(child)
                records.extend(selected)
        if found != set(requested) or not any(not r['is_replay'] for r in records):
            raise ValueError('missing requested replay or current-domain training scenes')
        if current_scene_ids is not None and {r['sample_idx'] for r in records if not r['is_replay']} != current_scene_ids:
            raise ValueError('diagnostic current scenes missing from native training templates')
        self.ldmr_records = records
        super().__init__(children)

    def __getitem__(self, index):
        sample = super().__getitem__(index)
        # BaseDataset can refetch another index after a transform returns None.
        # A silent replacement would invalidate reviewing/seat coverage.
        if sample['data_samples'].lidar_path != self.ldmr_records[index]['lidar_path']:
            raise ValueError('native pipeline replaced a sampler-selected replay scene')
        return sample


@DATA_SAMPLERS.register_module()
class DatasetLDMRReviewSampler(Sampler):
    """Resample membership only at LD review boundaries, shuffle each epoch.

    Membership lives in the main-process sampler, so persistent data workers
    cannot retain stale reviewing indices. Single-GPU execution is explicit.
    update_review accepts real measurement snapshots; provenance sealing is the
    caller's responsibility, as for the original scorer helpers.
    """
    def __init__(self, dataset, seed=200, shuffle=True):
        if get_dist_info()[1] != 1:
            raise ValueError('dataset LDMR reviewing currently requires one training rank')
        if not isinstance(dataset, DatasetLDMRReplayDataset):
            raise ValueError('review sampler requires a native dataset replay pool')
        self.dataset, self.seed, self.shuffle = dataset, seed, shuffle
        self.epoch, self.review_k = 0, -1
        self.indices = list(range(len(dataset)))
        self.review_receipt = None

    def __len__(self):
        return len(self.indices)

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __iter__(self):
        order = (torch.randperm(len(self), generator=torch.Generator().manual_seed(
            self.seed + self.epoch)).tolist() if self.shuffle else range(len(self)))
        return iter([self.indices[i] for i in order])

    def update_review(self, snapshots, expected_steps, review_k):
        if type(review_k) is not int or review_k != self.review_k + 1:
            raise ValueError('review segments must advance exactly once in order')
        if any(s['stage'] != self.dataset.stage for s in snapshots):
            raise ValueError('review measurement stage differs from training dataset')
        expected = {(r['sample_idx'], r['replay_from_stage'])
                    for r in self.dataset.ldmr_records}
        if any({(s['scene_id'], s['save_stage']) for s in snapshot['seats']} != expected
               for snapshot in snapshots):
            raise ValueError('review measurements must cover the actual training pool')
        weights = dataset_review_weights(snapshots, self.dataset.protocol,
            expected_steps)['weights_by_uid']
        indices, debug = dataset_review_indices(self.dataset.ldmr_records, weights,
            seed=self.seed, stage=self.dataset.stage, review_k=review_k)
        self.indices = list(indices)
        self.review_k = review_k
        self.review_receipt = dict(review_k=review_k, steps=list(expected_steps),
            weights_by_uid=weights, indices=list(indices), debug=debug)
        return deepcopy(self.review_receipt)

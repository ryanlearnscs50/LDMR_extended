"""Cross the real TR3D training dataset/bank boundary without fitting a model."""
import copy
import pickle
import random

from mmcv import Config
import numpy as np
import pytest

from mmdet3d.datasets import build_dataset
from mmdet3d.datasets.incremental_mappings import create_mapping_from_config
from mmdet3d.datasets.object_memory_bank import ObjectMemoryBank
from mmdet3d.datasets.scene_memory_bank import SceneMemoryBank
from mmdet3d.utils.incremental_paths import IncrementalPaths
from tools.incremental_scene.memory_config import normalize_memory_mode
from tools.train_incremental_scene import _attach_object_memory_insertion


def _write_infos(root, dataset, stages):
    rows = []
    # A distinct carrier per stage allows us to distinguish pasted old labels
    # from full replay rows and from old objects naturally present in the scene.
    for step, stage in enumerate(stages, 1):
        scene = f'{step:06d}'
        labels = stage['nyu40_ids'] if dataset == 'scannet' else stage['class_indices']
        names = list(stage['class_names'])
        alignment = np.eye(4, dtype=np.float32)
        if dataset == 'scannet':
            labels = [0, *labels]
            names = ['ignored', *names]
            alignment[:3, 3] = [5, -3, 2]
        centers = np.arange(len(labels), dtype=np.float32) * 2
        boxes = np.ones((len(labels), 6 if dataset == 'scannet' else 7), dtype=np.float32)
        boxes[:, :3] = np.column_stack((centers, np.zeros_like(centers), np.ones_like(centers)))
        if boxes.shape[1] == 7:
            boxes[:, 6] = .3
        source = np.zeros((len(labels) * 24 + 2, 6), dtype=np.float32)
        source[:-2, :3] = np.repeat(boxes[:, :3], 24, axis=0)
        source[-2:, :3] = [[-10, -10, 0], [100, 100, 3]]
        source[:, :3] -= alignment[:3, 3]
        source.tofile(root / (scene + '.bin'))
        rows.append(dict(point_cloud=dict(lidar_idx=scene), image=dict(image_idx=scene),
            sample_idx=scene, pts_path=scene + '.bin', pts_instance_mask_path='mask.bin',
            pts_semantic_mask_path='mask.bin', annos=dict(gt_num=len(labels),
                gt_boxes_upright_depth=boxes, axis_align_matrix=alignment,
                name=np.asarray(names), **{'class': np.asarray(labels)})))
    path = root / 'infos.pkl'
    path.write_bytes(pickle.dumps(rows))
    return str(path)


@pytest.mark.parametrize('dataset', ['scannet', 'sunrgbd'])
@pytest.mark.parametrize('split', [3, 5])
@pytest.mark.parametrize('method,mode', [('ldmr', 'scene'), ('tr3d_obj', 'object')])
def test_training_dataset_replays_checkpoint(tmp_path, dataset, split, method, mode):
    cfg = Config.fromfile(f'configs/memory/{dataset}_s{split}_{method}.py')
    assert normalize_memory_mode(cfg) == mode
    stages = cfg.stage_definitions
    assert len(stages) == split
    mappings = create_mapping_from_config(stages)
    annotation = _write_infos(tmp_path, dataset, stages)
    pseudo_label = stages[0]['nyu40_ids'][0] if dataset == 'scannet' else 0
    pseudo = dict(boxes=np.asarray([[50, 0, 1, 1, 1, 1]], dtype=np.float32),
                  labels=np.asarray([pseudo_label]), scores=np.asarray([.99]),
                  num_detections=1, label_space='nyu40', center_type='gravity',
                  axis_aligned=True, box_type='upright_depth_6d')
    paths = IncrementalPaths(tmp_path)
    for stage_id in range(2, split + 1):
        pseudo_path = paths.pseudo_label_file(stage_id)
        pseudo_path.parent.mkdir(parents=True, exist_ok=True)
        pseudo_path.write_bytes(pickle.dumps({f'{stage_id:06d}': pseudo}))
    if mode == 'object':
        policy = dict(cfg.object_memory_config)
        insertion = policy.pop('insertion')
        bank = ObjectMemoryBank(**policy, random_seed=1)
    else:
        policy = dict(cfg.scene_memory_config)
        policy.update(max_memory_scenes=1,
                      stage_scene_counts=[1] * split, debug_mode=False)
        bank = SceneMemoryBank(**policy)
    for stage_id in range(1, split + 1):
        inner = copy.deepcopy(cfg.data.train.dataset)
        inner.update(stage_definition=stages[stage_id-1], all_stage_definitions=stages,
                     mappings=mappings, data_root=str(tmp_path), ann_file=annotation,
                     scene_dedup_strategy=cfg.scene_dedup_strategy if 'scene_dedup_strategy' in cfg else 'keep_both',
                     use_pseudo_labels=cfg.use_pseudo_labels, pseudo_label_config=cfg.pseudo_label_config,
                     work_dir=str(tmp_path), experiment_dir=str(tmp_path), **{f'{mode}_memory_bank': bank})
        # Retain the native loading/alignment/formatting transforms. Choosing a
        # small sample count keeps this a CPU fixture and exercises PointSample.
        for transform in inner.pipeline:
            if transform['type'] == 'PointSample':
                transform['num_points'] = 96
        if mode == 'object':
            _attach_object_memory_insertion(inner, bank, insertion)
        ds = build_dataset(inner)
        new = set(stages[stage_id - 1]['class_indices'])
        old = {cid for stage in stages[:stage_id - 1] for cid in stage['class_indices']}
        if stage_id > 1:
            random.seed(1)
            np.random.seed(1)
            if mode == 'object':
                assert len(ds) == 1
                labels = ds[0]['gt_labels_3d'].data.tolist()
                assert ds.data_infos[0]['annos']['gt_num'] == len(new) + 1
                assert 2 <= sum(label in old for label in labels) <= 4
                assert set(labels) & new == new
            else:
                expected = [set(stages[e['save_stage'] - 1]['class_indices'])
                            for e in bank.list_memory_entries()]
                label_sets = [set(ds[index]['gt_labels_3d'].data.tolist()) for index in range(len(ds))]
                assert (new | {0}) in label_sets
                assert len(label_sets) == len(expected) + 1
                assert all(any(saved <= found and not new & found for found in label_sets)
                           for saved in expected)
        state_path = str(tmp_path / f'stage{stage_id}.pkl')
        if mode == 'object':
            ds.update_memory_bank_from_stage()
            assert set(bank.get_stored_classes()) == old | new
            if dataset == 'scannet':
                for obj in bank.get_all_exemplars():
                    source_stage = stages[obj['stage_id'] - 1]
                    expected_row = 1 + list(source_stage['nyu40_ids']).index(obj['nyu40_id'])
                    assert obj['object_idx'] == expected_row
                    np.testing.assert_allclose(obj['points'][:, :3], 0)
            bank.save_state(state_path, stage_id=stage_id)
            bank = ObjectMemoryBank.load_state(state_path)
            assert bank.loaded_stage_id == stage_id
        elif stage_id < split:
            terms = {f'{i:06d}': {i: {cid: dict(g=.2, r_best=.5, d=.1, u=.1,
                                                 r_start=.3, r_end=.4)
                                       for cid in range(mappings['num_classes'])}}
                     for i in range(1, stage_id + 1)}
            ds.update_scene_memory_bank_from_stage(learning_dynamics_design2_payload=dict(
                stage_id=stage_id, q_metric='recall', class_need={cid: .1 for cid in old | new},
                seat_class_terms=terms))
            assert len(bank.list_memory_entries()) == 1
            bank.save_checkpoint(state_path, stage_id)
            bank = SceneMemoryBank.load_checkpoint(state_path, expected_stage=stage_id)

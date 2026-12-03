"""Exercise native replay batches from actual stage-bank exports, without training."""
import itertools
import os
from pathlib import Path
import pickle
import subprocess
import sys
from argparse import Namespace

import numpy as np
import pytest
from mmengine.config import Config
from mmengine.registry import init_default_scope
from mmdet3d.registry import DATASETS

from ldmr_unidet3d import host, sunrgbd_host  # host registrations
from ldmr_unidet3d.configuration import stage_config
from ldmr_unidet3d.data import convert_info
from ldmr_unidet3d.objects import load_crops
from ldmr_unidet3d.protocol import class_protocol
from ldmr_unidet3d.pseudo import geometry_digest, write_pseudo
from ldmr_unidet3d.recipes import apply_reference_recipe
from ldmr_unidet3d.sequence import sha256
from ldmr_unidet3d.sunrgbd import convert_info as convert_sun, voxel_groups

TOOLS = Path(__file__).resolve().parents[1] / 'tools'


def fixture_scene(directory, protocol):
    ids = [protocol.visible_classes(s)[0] for s in range(1, len(protocol.stages) + 1)]
    sun = getattr(protocol, 'dataset', None) == 'sunrgbd'
    grid = np.array(list(itertools.product([-.5, 0., .5], repeat=3)), np.float32)
    boxes, points = [], []
    for i, cid in enumerate(ids):
        box = np.array([4. * i, 4. * i, 1., 1., 1., 1.], np.float32)
        xyz = grid.copy()
        if sun:
            box = np.r_[box, np.float32(.4)]
            c, s = np.cos(box[6]), np.sin(box[6])
            xyz[:, :2] = xyz[:, :2] @ [[c, s], [-s, c]]
        points.append(xyz + box[:3])
        boxes.append(box)
    xyz = np.concatenate(points)
    rows = np.column_stack((xyz, np.full_like(xyz, .5 if sun else 127)))
    rows.tofile(directory / 'points.bin')
    raw = np.array([protocol.raw_ids[cid] for cid in ids])
    info = dict(point_cloud=dict(lidar_idx='000001', num_features=6), pts_path='points.bin',
                annos=dict(gt_num=len(ids), name=[protocol.names[cid] for cid in ids],
                           gt_boxes_upright_depth=np.array(boxes), axis_align_matrix=np.eye(4),
                           **{'class': raw}))
    groups = directory / 'groups.bin'
    if sun:
        voxel_groups(rows, .05).tofile(groups)
        record = convert_sun(info, protocol, directory, groups, .05)
    else:
        np.arange(len(rows), dtype=np.int64).tofile(groups)
        info.update(pts_semantic_mask_path='sem.bin', pts_instance_mask_path='ins.bin')
        np.repeat(raw, len(grid)).astype(np.int64).tofile(directory / 'sem.bin')
        np.repeat(np.arange(len(ids)) + 11, len(grid)).astype(np.int64).tofile(directory / 'ins.bin')
        record = convert_info(info, protocol, data_root=directory, superpoint_path=groups,
                              box_label_space='nyu40')
    full = directory / 'full.pkl'
    full.write_bytes(pickle.dumps(dict(data_list=[record])))
    return full, ids


@pytest.mark.parametrize('setting', [
    'scannet35_s3_freqorder_15_10_10', 'scannet35_s5_freqorder',
    'sunrgbd40_s3_20_10_10_freqorder', 'sunrgbd40_s5_freqorder'])
@pytest.mark.parametrize('mode,recipe', [('object', 'tr3d_obj'), ('scene', 'ldmr')])
def test_exports_and_native_batches_at_every_transition(tmp_path, setting, mode, recipe):
    legacy = os.environ.get('LDMR_LEGACY_PYTHON')
    if not legacy:
        pytest.skip('set LDMR_LEGACY_PYTHON to run cross-runtime replay fixtures')
    protocol = class_protocol(setting)
    opts = Namespace(recipe=recipe, stage_setting=setting, memory_mode=mode,
                     ld_epochs=None, reviewing=False, epochs=12, batch_size=1)
    apply_reference_recipe(opts)
    full, ids = fixture_scene(tmp_path, protocol)
    common = ['--input', full, '--memory-mode', mode, '--stage-setting', setting]
    env = dict(os.environ)
    env.pop('PYTHONPATH', None)
    for stage in range(1, len(protocol.stages)):
        bank = tmp_path / str(stage)
        cmd = [legacy, TOOLS / 'export_memory.py', *common, '--output-dir', bank, '--stage', stage]
        if mode == 'object':
            cmd += ['--object-policy', opts.object_policy, '--object-selector', opts.object_selector,
                    '--objects-per-class', opts.objects_per_class, '--max-objects', opts.max_objects,
                    '--min-points', opts.min_points]
        if stage > 1:
            cmd += ['--previous-bank', tmp_path / str(stage - 1) / 'bank.pkl']
            if mode == 'object':
                cmd += ['--previous-crops', tmp_path / str(stage - 1) / 'crops.pkl']
        subprocess.run(list(map(str, cmd)), env=env, check=True)
        check_native_batch(tmp_path, common, bank, stage + 1, mode, protocol, opts, ids)


def check_native_batch(tmp_path, common, bank, stage, mode, protocol, opts, ids):
    train = tmp_path / f'train_{stage}.pkl'
    cmd = [sys.executable, TOOLS / 'prepare_stage_infos.py', *common, '--output', train,
           '--stage', stage, '--split', 'train']
    if mode == 'scene':
        cmd += ['--replay-records', bank / 'replay_records.pkl']
    else:
        assert {c['class_id'] for c in load_crops(bank / 'crops.pkl', protocol, stage - 1)} == set(ids[:stage - 1])
    subprocess.run(list(map(str, cmd)), check=True)
    records = pickle.loads(train.read_bytes())['data_list']
    pseudo = tmp_path / f'pseudo_{stage}.json'
    write_pseudo(pseudo, {r['sample_idx']: dict(boxes=[], scores=[], labels=[]) for r in records},
                 protocol, stage, teacher_sha256='a' * 64, train_info_sha256=sha256(train),
                 geometry_sha256=geometry_digest(records), teacher_config_sha256='b' * 64,
                 policy_name='tr3d_obj' if mode == 'object' else 'ldmr')
    base = Config.fromfile(str(Path(os.environ['UNIDET3D_ROOT']) / 'configs/unidet3d_1xb8_scannet.py'))
    cfg = stage_config(base.to_dict(), protocol, stage, train_info=train, val_info=train, work_dir=tmp_path,
                       memory_mode=mode, epochs=1, target_mode='boxes',
                       crop_path=bank / 'crops.pkl' if mode == 'object' else None,
                       object_policy=getattr(opts, 'object_policy', 'ldmr_weighted'),
                       pseudo_path=pseudo, teacher_sha256='a' * 64)
    init_default_scope('mmdet3d')
    dataset = DATASETS.build(cfg['train_dataloader']['dataset'])
    np.random.seed(0)
    old = set(ids[:stage - 1])
    current = ids[stage - 1]
    seen = set()
    for i in range(64):
        sample = dataset[i % len(dataset)]
        data = sample['data_samples']
        labels = data.gt_instances_3d.labels_3d.tolist()
        assert current in labels and set(labels) <= old | {current}
        assert len(sample['inputs']['points']) == len(data.gt_pts_seg.sp_pts_mask)
        if mode == 'object':
            assert len(labels) == 1 + data.metainfo['ldmr_inserted_count']
        seen.update(labels)
        if (old <= seen if mode == 'object' else old & seen):
            break
    # A same-scene scene snapshot may retain just one old stage under the budget.
    assert current in seen and (old <= seen if mode == 'object' else old & seen)

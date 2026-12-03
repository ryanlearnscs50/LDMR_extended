"""Build six-domain object replay from native exports through native batch packing."""
from copy import deepcopy
import json
import os
from pathlib import Path
import pickle

import numpy as np
import torch
from mmengine.config import Config
from mmengine.dataset import Compose
from mmengine.registry import init_default_scope
from mmdet3d.structures import DepthInstance3DBoxes, DepthPoints

from ldmr_unidet3d import dataset_host
from ldmr_unidet3d.dataset_configuration import dataset_stage_config, protocol_from_config
from ldmr_unidet3d.dataset_objects import publish_bank
from ldmr_unidet3d.dataset_protocol import DATASET_ORDER
from ldmr_unidet3d.dataset_pseudo import dataset_pseudo_policy, training_classes
from ldmr_unidet3d.dataset_transforms import DatasetInsertObjects
from ldmr_unidet3d.sequence import sha256


def fixtures(tmp, protocol):
    inputs, exports = {}, {}
    for stage, domain in enumerate(DATASET_ORDER, 1):
        directory = tmp / domain
        directory.mkdir()
        rng = np.random.RandomState(191 + stage)
        points = rng.uniform(-.4, .4, (128, 6)).astype(np.float32)
        points[64:, :3] = rng.uniform(-10, 10, (64, 3))
        points[:, 3:] = 1 if domain == 'arkitscenes' else 255
        point = directory / 'points.bin'
        points.tofile(point)
        groups = directory / 'groups.bin'
        np.arange(len(points), dtype=np.int64).tofile(groups)
        sem, ins = directory / 'sem.bin', directory / 'ins.bin'
        np.repeat([7, 0], 64).astype(np.int64).tofile(sem)
        np.repeat([1, 0], 64).astype(np.int64).tofile(ins)
        yaw = domain == 'arkitscenes'
        box = np.array([[0, 0, 0, 1, 1, 1] + ([.4] if yaw else [])], np.float32)
        inputs[domain] = dict(lidar_points=dict(lidar_path=str(point)), lidar_path=str(point),
            super_pts_path=str(groups), sample_idx=domain, pts_semantic_mask_path=str(sem),
            pts_instance_mask_path=str(ins), axis_align_matrix=np.eye(4, dtype=np.float32),
            ann_info=dict(gt_bboxes_3d=DepthInstance3DBoxes(box, box_dim=box.shape[1],
                with_yaw=yaw, origin=(.5, .5, .5)), gt_labels_3d=np.array([0], np.int64)))
        export = directory / 'train.pkl'
        record = dict(sample_idx=domain, dataset=domain, lidar_points=dict(lidar_path=str(point)),
                      annos=dict(gt_boxes_upright_depth=box, axis_align_matrix=np.eye(4),
                                 **{'class': np.asarray(protocol.local_to_global[domain][:1])}))
        export.write_bytes(pickle.dumps(dict(format_version=1, dataset=domain, split='train',
            dataset_classes=protocol.classes, global_classes=protocol.global_classes,
            protocol_id=protocol.identity, annotations_sha256={str(point):sha256(point)},
            records=[record])))
        exports[domain] = dict(train=str(export))
    manifest = tmp / 'exports.json'
    manifest.write_text(json.dumps(exports))
    return manifest, inputs


def empty_teacher(tmp, protocol, stage, record, checkpoint):
    point = record['lidar_path']
    sources = {point: sha256(point)}
    groups = record['super_pts_path']
    artifact = tmp / f'pseudo_{stage}.json'
    artifact.write_text(json.dumps(dict(version=1, protocol_id=protocol.identity, stage=stage,
        teacher_method='tr3d_obj', teacher_stage=stage-1, teacher_sha256=sha256(checkpoint), teacher_config_sha256='a'*64,
        global_classes=list(protocol.global_classes), eligible_global_ids=list(protocol.pseudo_classes(stage)),
        coordinates='native_depth_gravity', policy=dataset_pseudo_policy(stage), annotations=sources,
        geometry=sources, sources=sources, superpoints={groups: sha256(groups)},
        predictions={point: dict(boxes=[], scores=[], labels=[])})))
    return artifact


def test_packed_object_batches_at_five_domain_transitions(tmp_path):
    init_default_scope('mmdet3d')
    path = Path(os.environ['UNIDET3D_ROOT']) / 'configs/unidet3d_1xb8_scannet_s3dis_multiscan_3rscan_scannetpp_arkitscenes.py'
    base = Config.fromfile(str(path)).to_dict()
    protocol = protocol_from_config(base)
    manifest, inputs = fixtures(tmp_path, protocol)
    bank = None
    roots = {domain: tmp_path / domain for domain in DATASET_ORDER}
    for stage, domain in enumerate(DATASET_ORDER, 1):
        checkpoint = pseudo = None
        if stage > 1:
            checkpoint = tmp_path / f'teacher_{stage}'
            checkpoint.write_text(domain)
            pseudo = empty_teacher(tmp_path, protocol, stage, inputs[domain], checkpoint)
        native = dataset_stage_config(base, stage, roots, tmp_path, 1, method='tr3d_obj',
            target_mode='boxes', object_bank=bank, pseudo_path=pseudo, previous_checkpoint=checkpoint)
        if stage > 1:
            np.random.seed(2)
            transforms = native['train_dataloader']['dataset']['datasets'][0]['pipeline']
            pipeline = Compose(transforms)
            labels = training_classes(protocol, stage, domain)
            for _ in range(16):
                sample = pipeline(deepcopy(inputs[domain]))
                data = sample['data_samples']
                n = data.dataset_inserted_count
                if n:
                    break
            assert n > 0 and len(data.gt_instances_3d.labels_3d) == n + 1
            assert len(sample['inputs']['points']) == len(data.gt_pts_seg.sp_pts_mask)
            assert all(labels[i] in protocol.seen_classes(stage - 1)
                       for i in data.gt_instances_3d.labels_3d[-n:].tolist())
            if domain == 'arkitscenes':
                assert torch.allclose(sample['inputs']['points'][-1, 3:], sample['inputs']['points'][0, 3:])
        bank = publish_bank(manifest, stage, tmp_path / f'bank_{stage}.pkl', previous=bank, seed=201)
        if stage == 2:
            check_mask_batch(bank, protocol, inputs['s3dis'])


def check_mask_batch(bank, protocol, record):
    """CDCIL keeps native mask GT and the separate pending teacher boxes."""
    rows = np.fromfile(record['lidar_path'], np.float32).reshape(-1, 6)
    natural = torch.tensor([[True, False]])
    teacher = DepthInstance3DBoxes(torch.empty((0, 6)), box_dim=6, with_yaw=False)
    transform = DatasetInsertObjects(bank, 3, protocol.seen_classes(3), 's3dis', mask_targets=True)
    np.random.seed(2)
    result = transform(dict(points=DepthPoints(rows, points_dim=6), gt_labels_3d=torch.tensor([0]),
        gt_sp_masks=natural, pts_instance_mask=np.repeat([0, -1], 64), sp_pts_mask=np.repeat([0, 1], 64),
        gt_bboxes_3d=teacher))
    count = result['dataset_inserted_count']
    assert count > 0 and result['gt_bboxes_3d'] is teacher
    assert result['gt_sp_masks'].shape == (1 + count, 2 + count)
    assert torch.equal(result['gt_sp_masks'][0, :2], natural[0])
    assert len(result['points']) == len(result['pts_instance_mask']) == len(result['sp_pts_mask'])


def test_public_fixed_vocabulary_object_driver(tmp_path):
    import subprocess
    import sys
    base = Config.fromfile(str(Path(os.environ['UNIDET3D_ROOT']) /
        'configs/unidet3d_1xb8_scannet_s3dis_multiscan_3rscan_scannetpp_arkitscenes.py'))
    manifest, inputs = fixtures(tmp_path, protocol_from_config(base))
    for row in inputs.values():
        point = Path(row['lidar_path'])
        (point.parent / 'val.bin').write_bytes(point.read_bytes())
    roots = tmp_path / 'roots.json'
    roots.write_text(json.dumps({d: str(tmp_path / d) for d in DATASET_ORDER}))
    wrapper = tmp_path / 'native-python'
    helper = Path(__file__).with_name('native_sequence_fixture.py')
    wrapper.write_text(f'#!{sys.executable}\nimport runpy\nrunpy.run_path({str(helper)!r})\n')
    wrapper.chmod(0o755)
    tools = Path(__file__).resolve().parents[1] / 'tools'
    work = tmp_path / 'sequence'
    result = subprocess.run([sys.executable, str(tools / 'run_dataset_sequence.py'),
        '--host-python', str(wrapper), '--upstream-root', os.environ['UNIDET3D_ROOT'],
        '--roots-json', str(roots), '--exports-json', str(manifest), '--work-dir', str(work),
        '--method', 'tr3d_obj', '--target-mode', 'boxes', '--epochs', '1',
        '--validation-interval', '1', '--workers', '0'], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr + '\n'.join(
        log.read_text()[-2000:] for log in sorted(work.glob('stage_*.log')))
    state = json.loads((work / 'status.json').read_text())
    assert state['completed_stages'] == list(range(1, 7))
    teachers = [c for c in state['commands'] if c.get('kind') == 'teacher']
    assert [c['stage'] for c in teachers] == list(range(2, 7))
    for stage in range(2, 7):
        pseudo = json.loads((work / f'stage_{stage}_pseudo.json').read_text())
        preceding = work / f'stage_{stage-1}_{DATASET_ORDER[stage-2]}'
        assert pseudo['teacher_method'] == 'tr3d_obj'
        assert pseudo['teacher_sha256'] == sha256(preceding / 'epoch_1.pth')
        assert pseudo['teacher_config_sha256'] == sha256(preceding / 'resolved_stage.py')
    audit = tmp_path / 'audit.json'
    subprocess.run([sys.executable, str(tools / 'audit_dataset_sequence.py'),
                    str(work), '--output', str(audit)], check=True)
    report = json.loads(audit.read_text())
    assert report['status'] == 'passed' and report['method'] == 'tr3d_obj'
    assert all(s['loaded_transfer_checked'] for s in report['stages'][1:])

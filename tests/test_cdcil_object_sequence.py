"""Run the growing-head sequence and its native data transforms on CPU fixtures."""
import json
from itertools import product
from pathlib import Path
import pickle

import numpy as np
import torch
from mmengine import Config
from mmengine.registry import init_default_scope
from mmdet3d.registry import HOOKS, TRANSFORMS
from mmdet3d.structures import DepthInstance3DBoxes
from mmdet3d.structures.points import DepthPoints

from ldmr_cdcil import contract, pseudo_configuration, sequence
from ldmr_cdcil.contract import ORDER, manifest, stage_spec
from ldmr_cdcil.methods import method_id
from ldmr_cdcil.preflight import sha256
from ldmr_cdcil.pseudo_artifact import write
from ldmr_unidet3d.dataset_objects import load_bank
from ldmr_unidet3d.dataset_protocol import DatasetIncrementalProtocol


# Distinct, real native names identify which prior domain supplied each crop.
NAMES = ('window', 'washer', 'bookcase', 'backpack', 'bathtub', 'chair')
CROP_SIZE = 24
METHOD = 'tr3d_obj'


def rgb(stage):
    return np.array([27 * stage, 13 + 7 * stage, 253 - 7 * stage], np.float32)


def native_exports(root):
    protocol = DatasetIncrementalProtocol(manifest()['datasets_classes'])
    exports = {}
    for stage, (domain, name) in enumerate(zip(ORDER, NAMES), 1):
        folder = root / domain
        folder.mkdir()
        # Three copies of each corner give a known crop size and gravity center.
        corners = np.tile(list(product((-.4, .4), repeat=3)), (3, 1))
        floor = np.tile([[-10, -10, -2], [10, 10, -2]], (12, 1))
        xyz = np.concatenate((corners, floor))
        colors = np.tile(rgb(stage), (len(xyz), 1))
        if domain == 'arkitscenes':
            colors /= 255
        points = folder / 'scene.bin'
        np.column_stack((xyz, colors)).astype(np.float32).tofile(points)
        box = np.array([[0., 0., 0., 1., 1., 1., 0.]])
        ann = dict(gt_boxes_upright_depth=box, axis_align_matrix=np.eye(4),
                   **{'class': np.array([protocol.global_classes.index(name)])})
        record = dict(dataset=domain, sample_idx=domain, annos=ann,
                      lidar_points=dict(lidar_path=str(points)))
        export = folder / 'export.pkl'
        export.write_bytes(pickle.dumps(dict(
            format_version=1, dataset=domain, split='train', protocol_id=protocol.identity,
            dataset_classes=protocol.classes, global_classes=protocol.global_classes,
            records=[record], annotations_sha256={str(points): sha256(points)})))
        exports[domain] = dict(train=str(export))
        # prepare() fingerprints the native train/validation annotation inputs.
        if domain == 's3dis':
            names = [f's3dis_sp_infos_Area_{i}.pkl' for i in range(1, 7)]
        else:
            prefix = 'arkitscenes_offline' if domain == 'arkitscenes' else domain
            names = [f'{prefix}_infos_{split}.pkl' for split in ('train', 'val')]
        for filename in names:
            (folder / filename).write_bytes(pickle.dumps([record]))
    path = root / 'exports.json'
    path.write_text(json.dumps(exports))
    return path


def loaded_sample(path, stage):
    """Supply the native point/annotation loader output to the configured transforms."""
    cloud = np.fromfile(path, np.float32).reshape(-1, 6)
    groups = np.repeat([0, 1], CROP_SIZE)
    sample = dict(lidar_path=str(path), sp_pts_mask=groups.copy(),
                  points=DepthPoints(cloud, points_dim=6, attribute_dims=dict(color=[3, 4, 5])))
    if stage == 3:
        # Raw S3DIS semantic 10 is bookcase. The floor stays background.
        sample.update(pts_instance_mask=groups, pts_semantic_mask=np.where(groups == 0, 10, 1))
    else:
        natural = manifest()['datasets_classes'][ORDER[stage - 1]].index(NAMES[stage - 1])
        sample.update(gt_labels_3d=np.array([natural]),
                      gt_bboxes_3d=DepthInstance3DBoxes(
                          [[0, 0, 0, 1, 1, 1, 0]], box_dim=7,
                          with_yaw=stage == 2, origin=(.5, .5, .5)))
    return sample


def check_native_replay(pipeline, stage, path):
    kinds = [step['type'] for step in pipeline]
    assert kinds.count('DatasetInsertObjects') == int(stage > 1)
    if stage == 1:
        return
    steps = [TRANSFORMS.build(step) for step in pipeline[kinds.index('LoadAnnotations3D_') + 1:]]
    names = stage_spec(stage)['classes']
    seen = set()
    original = 2 * CROP_SIZE
    # Sample repeatedly from the unmodified probability and class-uniform policy.
    for seed in range(32):
        np.random.seed(seed)
        result = loaded_sample(path, stage)
        for step in steps:
            result = step(result)
        sample = result['data_samples']
        gt = sample.gt_instances_3d
        points = result['inputs']['points'].numpy()
        labels = gt.labels_3d.tolist()
        groups = sample.gt_pts_seg.sp_pts_mask.numpy()
        assert names[labels[0]] == NAMES[stage - 1]
        assert len(labels) - 1 <= 3
        assert len(points) == len(groups) == original + CROP_SIZE * (len(labels) - 1)
        natural_rgb = (rgb(stage) - 127.5) / 127.5
        np.testing.assert_allclose(points[:original, 3:], np.tile(natural_rgb, (original, 1)),
                                   atol=1e-6)
        if stage == 3:
            assert sample.cdcil_pseudo_instances.labels_3d.tolist() == [0]
            assert len(sample.cdcil_pseudo_instances.bboxes_3d) == 1
            instance = sample.gt_pts_seg.pts_instance_mask.numpy()
            assert len(instance) == len(points)
            np.testing.assert_array_equal(instance[:original], np.where(groups[:original] == 0, 0, -1))
            np.testing.assert_array_equal(gt.sp_masks[0], np.arange(gt.sp_masks.shape[1]) == 0)
        else:
            assert len(gt.bboxes_3d) == len(labels)
        for i, label in enumerate(labels[1:]):
            source = NAMES.index(names[label]) + 1
            assert source < stage
            seen.add(source)
            part = slice(original + i * CROP_SIZE, original + (i + 1) * CROP_SIZE)
            expected = (rgb(source) - 127.5) / 127.5
            np.testing.assert_allclose(points[part, 3:], np.tile(expected, (CROP_SIZE, 1)), atol=1e-6)
            assert np.all(groups[part] == 2 + i)
            if stage == 3:
                assert np.all(instance[part] == 1 + i)
                assert np.all(sample.gt_pts_seg.pts_semantic_mask.numpy()[part] == -1)
                np.testing.assert_array_equal(gt.sp_masks[1 + i],
                                              np.arange(gt.sp_masks.shape[1]) == 2 + i)
            else:
                np.testing.assert_allclose(points[part, :3].mean(0), gt.bboxes_3d.gravity_center[1 + i],
                                           atol=1e-5)
        if seen == set(range(1, stage)):
            break
    assert seen == set(range(1, stage))


def test_six_domain_object_sequence_consumes_prior_crops(tmp_path, monkeypatch):
    import unidet3d
    upstream = Path(unidet3d.__file__).resolve().parents[1]
    roots = {domain: str(tmp_path / domain) for domain in ORDER}
    exports = native_exports(tmp_path)
    backbone = tmp_path / 'backbone'
    backbone.write_bytes(b'fixture')
    output = tmp_path / 'sequence'
    monkeypatch.setattr(sequence, 'REFERENCE_BACKBONE_SHA256', sha256(backbone))
    # One real cloud stands in for each domain's full training population.
    monkeypatch.setattr(contract, 'TRAIN_SCENES', (1,) * 6)
    monkeypatch.setattr(pseudo_configuration, 'current_training_points',
                        lambda cfg: [str(tmp_path / cfg.cdcil.dataset / 'scene.bin')])
    dump = Config.dump

    def fast_dump(cfg, *args, **kwargs):
        object.__setattr__(cfg, '_format_python_code', False)
        return dump(cfg, *args, **kwargs)

    monkeypatch.setattr(Config, 'dump', fast_dump)
    sequence.prepare(roots, upstream, backbone, output, workers=0, method=METHOD, exports=exports)
    init_default_scope('mmdet3d')
    trained = []

    def subprocess_fixture(argv, **kwargs):
        if 'ldmr_cdcil.collect_pseudo' in argv:
            stage = int(argv[argv.index('--stage') + 1])
            teacher = Path(argv[argv.index('--checkpoint') + 1])
            assert argv[argv.index('--teacher-method') + 1] == METHOD
            directory = Path(argv[argv.index('--output') + 1])
            directory.mkdir()
            artifact = directory / 'pseudo.json'
            points = str(tmp_path / ORDER[stage - 1] / 'scene.bin')
            predicted = dict(boxes=[], labels=[], scores=[])
            if stage == 3:
                predicted = dict(boxes=[[100, 100, 100, 1, 1, 1]], labels=[0], scores=[.99])
            digest = write(artifact, stage, {points: predicted}, [points], teacher, exports,
                           [exports], [points], [exports], teacher_method=METHOD)
            (directory / 'receipt.json').write_text(json.dumps(dict(
                status='complete', analysis_only=False, stage=stage, teacher_sha256=sha256(teacher),
                teacher_method=METHOD, teacher_method_id=method_id(METHOD), full_training_scenes=1,
                collected_scenes=1, artifact=str(artifact), artifact_sha256=digest)))
            return

        assert 'tools/train.py' in argv[-4]
        cfg = Config.fromfile(argv[-3])
        stage = cfg.cdcil.stage
        assert cfg.cdcil.method == METHOD and cfg.cdcil.method_id == method_id(METHOD)
        banks = json.loads((output / 'receipt.json').read_text())['object_banks']
        assert cfg.cdcil.bank == (banks[-1] if banks else None)
        assert len(banks) == stage - 1
        entries = cfg.train_dataloader.dataset.datasets
        for entry in entries:
            inserts = [step for step in entry.pipeline if step['type'] == 'DatasetInsertObjects']
            assert [step.bank for step in inserts] == banks[-1:]
        path = tmp_path / ORDER[stage - 1] / 'scene.bin'
        check_native_replay(entries[0].pipeline, stage, path)
        trained.append(stage)
        spec = stage_spec(stage)
        head = 'decoder.outs_cls.2'
        checkpoint = dict(state_dict={head + '.weight': torch.ones(spec['head_rows'], 4),
                                      head + '.bias': torch.ones(spec['head_rows'])},
                          meta=dict(epoch=spec['epochs'], iter=spec['optimizer_steps']))
        HOOKS.build(cfg.custom_hooks[-1]).before_save_checkpoint(None, checkpoint)
        torch.save(checkpoint, Path(cfg.work_dir) / f"epoch_{spec['epochs']}.pth")

    random_state = np.random.get_state()
    monkeypatch.setattr(sequence.subprocess, 'run', subprocess_fixture)
    try:
        sequence.execute(output)
    finally:
        np.random.set_state(random_state)
    receipt = json.loads((output / 'receipt.json').read_text())
    assert trained == list(range(1, 7))
    assert receipt['status'] == 'training_complete_evaluation_pending'
    sequence.verify_inputs(receipt)
    assert len(receipt['object_banks']) == 6
    previous = None
    for stage, descriptor in enumerate(receipt['object_banks'], 1):
        bank = load_bank(descriptor, stage)
        assert bank['previous_sha256'] == previous
        assert sorted((crop['stage'], crop['class_name']) for crop in bank['crops']) == list(
            enumerate(NAMES[:stage], 1))
        previous = descriptor['sha256']

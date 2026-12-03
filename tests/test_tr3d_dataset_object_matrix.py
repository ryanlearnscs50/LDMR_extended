"""Apply each native dataset training pipeline to one synthetic scene per domain."""
import json
import pickle

from mmcv import Config
from mmcv.utils import import_modules_from_strings
import numpy as np
import pytest

from ldmr_cdcil import contract, tr3d_pseudo
from ldmr_cdcil.contexts import prediction_context
from ldmr_cdcil.learning_dynamics import scoring_protocol
from ldmr_cdcil.tr3d_configuration import stage_config
from ldmr_cdcil.tr3d_pseudo_configuration import configure
from ldmr_tr3d.configuration import dataset_stage_config, validate_checkpoint_method
from ldmr_unidet3d.dataset_objects import publish_bank, load_bank
from ldmr_unidet3d.dataset_pseudo import dataset_pseudo_policy
from ldmr_unidet3d.sequence import sha256
from mmdet3d.datasets import build_dataset


def _exports(root, protocol):
    exports = {}
    points = {}
    selected = []
    for domain in contract.ORDER:
        directory = root / domain
        directory.mkdir()
        cloud = np.zeros((26, 6), np.float32)
        cloud[:24, 2] = .5
        cloud[-2:, :3] = [[-10, -10, 0], [10, 10, 1]]
        rgb = np.asarray([255., 32., 128.], dtype=np.float32)
        cloud[:, 3:] = rgb / 255 if domain == 'arkitscenes' else rgb
        point = directory / 'scene.bin'
        cloud.tofile(point)
        points[domain] = point
        name = next(n for n in protocol.classes[domain] if n not in selected)
        selected.append(name)
        row = dict(sample_idx=protocol.scene_key(domain, point.name), dataset=domain,
                   lidar_points=dict(lidar_path=str(point)), annos=dict(gt_num=1,
                   gt_boxes_upright_depth=np.array([[0, 0, .5, .4, .8, 1, 0]], np.float32),
                   axis_align_matrix=np.eye(4), **{'class': np.array([protocol.global_classes.index(name)])}))
        native = directory / 'native.pkl'
        native.write_bytes(pickle.dumps({'data_list': [row]}))
        info = directory / 'train.pkl'
        info.write_bytes(pickle.dumps(dict(records=[row], dataset=domain, split='train',
            format_version=1, protocol_id=protocol.identity, global_classes=protocol.global_classes,
            dataset_classes=protocol.classes, annotations_sha256={str(native): sha256(native)},
            coordinate_policy='native_depth_gravity; align ScanNet points only')))
        validation = directory / 'val.pkl'
        validation_point = directory / 'val.bin'
        cloud.tofile(validation_point)
        valrow = dict(row, sample_idx=protocol.scene_key(domain, validation_point.name),
                      lidar_points=dict(lidar_path=str(validation_point)))
        validation.write_bytes(pickle.dumps(dict(pickle.loads(info.read_bytes()),
                                                 split='val', records=[valrow])))
        exports[domain] = dict(train=str(info), val=str(validation))
    manifest = root / 'exports.json'
    manifest.write_text(json.dumps(exports))
    return manifest, exports, points, selected


def _pseudo(root, stage, domain, protocol, point, teacher, vocabulary):
    hashes = {str(point): sha256(point)}
    old_global = protocol.pseudo_classes(stage)[0]
    old_name = protocol.global_classes[old_global]
    label = old_global if vocabulary == 'fixed' else contract.stage_spec(stage-1)['classes'].index(old_name)
    pred = {str(point): dict(boxes=[[4, 4, 1, 1, 1, 1, 0]], labels=[label], scores=[.99])}
    common = dict(version=1, stage=stage, teacher_sha256=sha256(teacher),
                  coordinates='native_depth_gravity', teacher_input_fields=['points'],
                  predictions=pred, policy=dataset_pseudo_policy(stage), annotations=hashes, sources=hashes)
    if vocabulary == 'fixed':
        common.update(protocol_id=protocol.identity, teacher_stage=stage-1, teacher_backbone='TR3D',
            teacher_config_sha256=sha256(teacher), global_classes=list(protocol.global_classes),
            eligible_global_ids=list(protocol.pseudo_classes(stage)), geometry=hashes, superpoints={})
    else:
        common.update(protocol_id=contract.PROTOCOL_ID, detector='tr3d', teacher_method='tr3d_obj',
            teacher_method_id=tr3d_pseudo.method_id('tr3d_obj'), readout=tr3d_pseudo.READOUT,
            analysis_only=False, teacher_context=prediction_context(stage-1, [domain]),
            points=hashes, teacher_config=hashes)
    artifact = root / f'pseudo{stage}.json'
    artifact.write_text(json.dumps(common))
    return artifact


@pytest.mark.parametrize('vocabulary', ['fixed', 'growing'])
def test_six_native_object_stages(tmp_path, monkeypatch, vocabulary):
    # Shrink only the cardinality/partition constants for the single-row archives.
    # Keep the reference order, per-domain vocabularies, pipelines and head rows.
    for name in ('TRAIN_SCENES', 'SAMPLES_PER_EPOCH', 'PARTITIONS'):
        monkeypatch.setattr(contract, name, (1,) * 6)
    protocol = scoring_protocol()
    manifest, exports, paths, source_names = _exports(tmp_path, protocol)
    base = Config.fromfile('configs/tr3d/tr3d_sunrgbd-3d-40class.py').to_dict()
    teacher = tmp_path / 'fixture.teacher'
    teacher.write_bytes(b'synthetic teacher identity for frozen predictions')
    bank = None
    for stage, domain in enumerate(contract.ORDER, 1):
        artifact = _pseudo(tmp_path, stage, domain, protocol, paths[domain], teacher, vocabulary) if stage > 1 else None
        prev = teacher if stage > 1 else None
        if vocabulary == 'fixed':
            cfg = dataset_stage_config(base, protocol, exports, stage, tmp_path,
                repeats=1, method='tr3d_obj', previous_checkpoint=prev, pseudo_path=artifact,
                object_bank=bank)
            inner = cfg['data']['train']['dataset']
            classes = protocol.global_classes
        else:
            cfg = stage_config(base, exports, contract.REFERENCE, stage, tmp_path, previous=prev)
            options = dict(path=str(artifact), digest=sha256(artifact), teacher_sha256=sha256(teacher),
                           teacher_method='tr3d_obj') if artifact else None
            cfg = configure(cfg, options, method='tr3d_obj', object_bank=bank)
            inner = cfg['data']['train']
            classes = contract.stage_spec(stage)['classes']
        assert not any(t['type'] == 'TR3DDatasetObjectReplay' for t in cfg['data']['val']['pipeline'])
        for transform in inner['pipeline']:
            if transform['type'] == 'PointSample':
                transform['num_points'] = 64
        import_modules_from_strings(**cfg["custom_imports"])
        ds = build_dataset(inner)
        np.random.seed(1)
        sample = ds[0]
        if vocabulary == 'fixed':
            rgb = np.asarray([1., 32. / 255., 128. / 255.], dtype=np.float32)
            def check_rgb(points):
                np.testing.assert_allclose(points[:, 3:6].numpy(), np.tile(rgb, (len(points), 1)))
            check_rgb(sample['points'].data)
            # The final eval dataset spans all domains in one pipeline.
            if stage == 6:
                evaluation = build_dataset(cfg['data']['test'])
                for i in range(len(evaluation)):
                    check_rgb(evaluation[i]['points'][0].data)
            if stage < 6:
                from ldmr_tr3d.dataset_pseudo import teacher_dataset_config
                teacher_input = teacher_dataset_config(cfg, exports, protocol, stage+1)
                check_rgb(build_dataset(teacher_input)[0]['points'][0].data)
        labels = sample['gt_labels_3d'].data.tolist()
        assert classes[labels[0]] == source_names[stage-1]
        if stage > 1:
            assert ds.get_ann_info(0)['dataset_pseudo_count'] == 1
            assert classes[labels[1]] == protocol.global_classes[protocol.pseudo_classes(stage)[0]]
            assert 1 <= len(labels[2:]) <= 3
            assert all(classes[i] in source_names[:stage-1] for i in labels[2:])
        else:
            assert len(labels) == 1
        assert len(sample['gt_bboxes_3d'].data) == len(labels)
        bank = publish_bank(manifest, stage, tmp_path/f'bank{stage}.pkl', previous=bank, seed=0)
        assert [c['class_name'] for c in load_bank(bank, stage)['crops']] == source_names[:stage]


def test_fixed_sequence_public_cli(tmp_path, monkeypatch):
    import runpy
    import subprocess
    import sys
    import torch
    from pathlib import Path
    from ldmr_tr3d.config_io import write_resolved_config
    from ldmr_tr3d.dataset_pseudo import teacher_dataset_config
    from ldmr_unidet3d import processes

    protocol = scoring_protocol()
    manifest, exports, paths, _ = _exports(tmp_path, protocol)
    run = tmp_path / 'run'
    base = Config.fromfile('configs/tr3d/tr3d_sunrgbd-3d-40class.py').to_dict()
    trained, teachers = [], []

    def worker(argv, **_):
        def arg(name):
            return argv[argv.index('--' + name) + 1]
        script = Path(argv[1]).name
        if script == 'audit_tr3d_dataset_sequence.py':
            subprocess.run(argv, check=True, capture_output=True)
        elif script == 'evaluate_tr3d_dataset_stage.py':
            cfg = Config.fromfile(arg('config'))
            checkpoint = torch.load(arg('checkpoint'), map_location='cpu')
            assert cfg.dataset_incremental.method == 'tr3d_obj'
            validate_checkpoint_method(checkpoint['meta'], cfg.dataset_incremental.method)
            with pytest.raises(ValueError, match='replay method'):
                validate_checkpoint_method(checkpoint['meta'], 'pseudo')
            assert cfg.dataset_incremental.stage == 6
            annotations = cfg.data.test.ann_files
            assert annotations == [exports[d]['val'] for d in contract.ORDER]
            Path(arg('output')).write_text(json.dumps(dict(protocol=cfg.dataset_incremental,
                scenes=6, checkpoint_sha256=sha256(arg('checkpoint')), config_sha256=sha256(arg('config')),
                metrics={d + '/mAP_' + t: 0. for d in contract.ORDER for t in ('0.25', '0.50')},
                annotation_sha256={path: sha256(path) for path in annotations})))
        else:
            stage = int(arg('stage'))
            domain = contract.ORDER[stage-1]
            if script == 'generate_tr3d_dataset_pseudo.py':
                cfg = Config.fromfile(arg('teacher-config'))
                teacher = Path(arg('checkpoint'))
                validate_checkpoint_method(torch.load(teacher, map_location='cpu')['meta'],
                                           cfg.dataset_incremental.method)
                with pytest.raises(ValueError, match='replay method'):
                    validate_checkpoint_method({}, 'tr3d_obj')
                assert teacher_dataset_config(cfg, exports, protocol, stage)['ann_files'] == [exports[domain]['train']]
                artifact = _pseudo(tmp_path, stage, domain, protocol, paths[domain], teacher, 'fixed')
                payload = json.loads(artifact.read_text())
                payload['teacher_config_sha256'] = sha256(arg('teacher-config'))
                Path(arg('output')).write_text(json.dumps(payload))
                teachers.append(stage)
            else:
                assert script == 'train_tr3d_dataset_stage.py' and arg('method') == 'tr3d_obj'
                work = Path(arg('work-dir'))
                work.mkdir()
                previous = Path(arg('previous-checkpoint')) if stage > 1 else None
                bank = json.loads(Path(arg('object-bank')).read_text()) if stage > 1 else None
                cfg = dataset_stage_config(base, protocol, exports, stage, str(work), epochs=1,
                    method=arg('method'), previous_checkpoint=previous, object_bank=bank,
                    pseudo_path=arg('pseudo-labels') if stage > 1 else None)
                if bank:
                    assert load_bank(bank, stage-1)['stage'] == stage-1
                write_resolved_config(Config(cfg), work/'resolved_stage.py')
                meta = dict(cfg['checkpoint_config']['meta'], epoch=1)
                torch.save(dict(meta=meta, state_dict={'w': torch.ones(1)}, optimizer={'state': 1}),
                           work/'epoch_1.pth')
                if previous:
                    (work/'loaded_initialization.json').write_text(json.dumps(dict(
                        loaded_state_exact=True, stage=stage, protocol_id=protocol.identity,
                        checkpoint_sha256=sha256(previous), matched_tensors=1)))
                trained.append(stage)
        return 0

    monkeypatch.setattr(processes, 'run_managed', worker)
    cli = 'adapters/tools/run_tr3d_dataset_sequence.py'
    monkeypatch.setattr(sys, 'argv', [cli, '--exports-json', str(manifest), '--work-dir', str(run),
                                     '--epochs', '1', '--method', 'tr3d_obj'])
    runpy.run_path(cli, run_name='__main__')
    assert trained == list(range(1, 7)) and teachers == list(range(2, 7))
    status = json.loads((run/'status.json').read_text())
    assert status['status'] == 'complete'
    for stage in trained:
        descriptor = json.loads((run/f'stage_{stage}_object_bank.json').read_text())
        assert status['artifact_hashes'][str(stage)][descriptor['path']] == descriptor['sha256']


@pytest.mark.parametrize('shared_stage1', [False, True])
def test_growing_sequence_public_cli(tmp_path, monkeypatch, shared_stage1):
    import sys
    from pathlib import Path
    import torch
    from ldmr_cdcil import shared_stage1 as shared, tr3d_sequence, tr3d_neutral
    from ldmr_cdcil.tr3d_transition import HEAD_W, HEAD_B

    for name in ('TRAIN_SCENES', 'SAMPLES_PER_EPOCH', 'PARTITIONS'):
        monkeypatch.setattr(contract, name, (1,) * 6)
    protocol = scoring_protocol()
    manifest, _, paths, _ = _exports(tmp_path, protocol)
    base = Path('configs/tr3d/tr3d_sunrgbd-3d-40class.py').resolve()
    run = tmp_path/'run'
    args = ['tr3d_sequence', '--base', str(base), '--exports', str(manifest), '--upstream',
            str(contract.REFERENCE), '--output', str(run), '--workers', '0', '--execute',
            '--method', 'tr3d_obj']
    trained, teachers = [], []

    def save_stage(work, stage, method, inputs, state=None):
        spec = contract.stage_spec(stage)
        if state is None:
            width = len(spec['classes'])
            state = {HEAD_W: torch.ones(2, width), HEAD_B: torch.ones(1, width)}
        meta = dict(cdcil_detector='tr3d', cdcil_protocol_id=contract.PROTOCOL_ID,
            cdcil_stage=stage, cdcil_method=method, cdcil_method_id=tr3d_pseudo.method_id(method),
            epoch=spec['epochs'], iter=spec['optimizer_steps'], prepared_inputs=inputs)
        checkpoint = work/'complete.pth'
        torch.save(dict(meta=meta, state_dict=state), checkpoint)
        report = dict(status='complete', analysis_only=False, stage=stage, method=method,
                      checkpoint=str(checkpoint), sha256=sha256(checkpoint))
        (work/'completion.json').write_text(json.dumps(report))

    if shared_stage1:
        donor = tmp_path/'donor'
        receipt = tr3d_sequence.prepare(base, manifest, contract.REFERENCE, donor,
                                        method='pseudo', workers=0)
        (donor/'stage1').mkdir()
        save_stage(donor/'stage1', 1, 'pseudo', receipt['inputs'])
        bundle = shared.publish(donor/'receipt.json', 'tr3d', tmp_path/'bundle')
        args.extend(['--shared-stage1', bundle['path']])

    def worker(argv, **_):
        def arg(name):
            return argv[argv.index('--' + name) + 1]
        if 'ldmr_cdcil.tr3d_collect_pseudo' in argv:
            stage = int(arg('stage'))
            domain = contract.ORDER[stage-1]
            teacher = Path(arg('checkpoint'))
            tr3d_pseudo.validate_teacher(torch.load(teacher, map_location='cpu'), stage-1, arg('teacher-method'))
            output = Path(arg('output'))
            output.mkdir()
            artifact = _pseudo(tmp_path, stage, domain, protocol, paths[domain], teacher, 'growing')
            (output/'receipt.json').write_text(json.dumps(dict(analysis_only=False,
                artifact=str(artifact), artifact_sha256=sha256(artifact))))
            teachers.append(stage)
        else:
            assert 'ldmr_cdcil.tr3d_train' in argv
            cfg = Config.fromfile(arg('config'))
            stage = cfg.cdcil.stage
            assert cfg.cdcil.method == 'tr3d_obj'
            inputs = json.loads(Path(arg('inputs')).read_text())
            state = None
            if stage > 1:
                bank = cfg.cdcil.object_bank
                assert load_bank(bank, stage-1)['stage'] == stage-1
                assert inputs[bank.path] == bank.sha256
                init = torch.load(cfg.load_from, map_location='cpu')
                assert init['meta']['initialization_only'] and 'optimizer' not in init
                state = init['state_dict']
            save_stage(Path(cfg.work_dir), stage, cfg.cdcil.method, inputs, state)
            trained.append(stage)

    monkeypatch.setattr(tr3d_sequence.subprocess, 'run', worker)
    monkeypatch.setattr(sys, 'argv', args)
    tr3d_sequence.main()
    receipt = json.loads((run/'receipt.json').read_text())
    assert receipt['status'] == 'training_complete_evaluation_pending'
    assert trained == list(range(2 if shared_stage1 else 1, 7))
    assert teachers == list(range(2, 7))
    assert [d['stage'] for d in receipt['banks']] == list(range(1, 7))
    assert len(receipt['stages']) == 6
    if shared_stage1:
        assert receipt['stages'][0]['shared_stage1']['donor_method'] == 'pseudo'
        assert not (run/'stage1').exists()

    # The stage trainer and separate pooled-export CLI agree on method identity.
    final = receipt['stages'][-1]['checkpoint']
    captured = []
    def check_export(base, exports, upstream, checkpoint, output, method, *args, **kwargs):
        assert method == 'tr3d_obj'
        tr3d_pseudo.validate_teacher(torch.load(checkpoint, map_location='cpu'), 6, method)
        captured.append(method)
    monkeypatch.setattr(tr3d_neutral, 'export', check_export)
    monkeypatch.setattr(sys, 'argv', ['tr3d_neutral', '--base', str(base), '--exports', str(manifest),
        '--upstream', str(contract.REFERENCE), '--checkpoint', final, '--output', str(tmp_path/'unused'),
        '--method', 'tr3d_obj'])
    tr3d_neutral.main()
    assert captured == ['tr3d_obj']

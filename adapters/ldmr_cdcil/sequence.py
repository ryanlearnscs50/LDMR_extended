"""Local six-stage reference FT and pseudo driver. Training completion is not final scoring.

Prepare configs without launching GPUs by default. --execute requires a real
backbone and a fresh output directory; failed runs are preserved for inspection.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from .configuration import activate, training_config, evaluation_config
from .contract import REFERENCE, PROTOCOL_ID, stage_spec, validate_checkpoint_metadata
from .preflight import sha256
from .methods import method_contract, method_id, validate_completed

# Public release named by the pinned reference README; downloaded and load-audited.
REFERENCE_BACKBONE_SHA256 = '9ba46231ff62d831c24d1e42e99e0e8c61978857d7f0475e39e002cce34cb7b6'



def prepare(roots, upstream, backbone, output, seed=0, workers=2, method='fine_tuning', exports=None, legacy_python=None):
    if method == 'ldmr' and (not exports or not legacy_python):
        raise ValueError('LDMR orchestration requires native exports and legacy Python')
    if method == 'tr3d_obj' and not exports:
        raise ValueError('object replay requires a native training export manifest')
    contract = method_contract(method)
    activate(upstream)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    backbone = Path(backbone).resolve()
    configs = []
    annotations = {}
    for stage in range(1,7):
        work = output / f'stage{stage}'
        cfg = training_config(stage, roots, work, backbone,
            previous=work/'init_from_prev.pth' if stage > 1 else None,
            seed=seed, workers=workers)
        if method in ('pseudo', 'ldmr', 'tr3d_obj'):
            cfg.cdcil.pending_method = method
        for split in ('train', 'val'):
            for entry in cfg[split+'_dataloader'].dataset.datasets:
                annotation = Path(entry.data_root)/entry.ann_file
                annotations[str(annotation)] = sha256(annotation)
        path = output/f'stage{stage}.py'
        cfg.dump(str(path))
        configs.append(str(path))
    evaluation_config(6, roots, output/'evaluation',
        output/'stage6/epoch_160.pth', workers).dump(str(output/'evaluation.py'))
    root_manifest = output/'collection_roots.json'
    root_manifest.write_text(json.dumps(roots, indent=2)+'\n')
    receipt = dict(protocol_id=PROTOCOL_ID, status='prepared_not_trained',
        source_root=str(REFERENCE.parent.parent.parent.resolve()),
        method=method, method_id=method_id(method), method_contract=contract,
        root_manifest=str(root_manifest), root_manifest_sha256=sha256(root_manifest),
        backbone=str(backbone), backbone_sha256=sha256(backbone) if backbone.is_file() else None,
        backbone_reference_match=(sha256(backbone) == REFERENCE_BACKBONE_SHA256) if backbone.is_file() else False,
        upstream=str(Path(upstream).resolve()), roots=roots, seed=seed,
        configs={p:sha256(p) for p in configs},
        annotations=annotations,
        upstream_source={str(p.resolve()):sha256(p)
            for folder in ('unidet3d', 'tools')
            for p in (Path(upstream)/folder).rglob('*.py')},
        source={str(p.relative_to(REFERENCE.parent)):sha256(p)
                for p in REFERENCE.parent.rglob('*.py')}, stages=[])
    if method in ('pseudo', 'ldmr', 'tr3d_obj'):
        repo = REFERENCE.parent.parent.parent
        dependencies = list(REFERENCE.parent.parent.rglob('*.py')) + [
            repo/'mmdet3d/datasets/pseudo_label_utils.py',
            repo/'configs/incremental/scannet/tr3d_dynamic_head_s5_pseudo_memory_ld_design2_reviewing.py']
        receipt['method_source'] = {str(p.resolve()):sha256(p) for p in dependencies}
    if method == 'tr3d_obj':
        manifest = Path(exports).resolve()
        native = json.loads(manifest.read_text())
        paths = [manifest] + [Path(native[domain]['train']).resolve() for domain in roots]
        receipt.update(exports=str(manifest), object_inputs={str(p): sha256(p) for p in paths},
                       object_banks=[])
    if method == 'ldmr':
        from .ldmr_sequence import prepare_dependencies
        receipt.update(prepare_dependencies(exports, legacy_python))
    repo = REFERENCE.parent.parent.parent
    receipt['training_source'] = {str(p.resolve()): sha256(p)
        for folder in ('adapters', 'mmdet3d', 'configs', 'tools')
        for p in (repo/folder).rglob('*.py')}
    (output/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    return receipt


def verify_inputs(receipt):
    for path, digest in receipt.get('training_source', {}).items():
        if sha256(path) != digest:
            raise ValueError('prepared training source changed')
    if receipt.get('method') == 'tr3d_obj':
        from ldmr_unidet3d.sequence import verify_hashes
        verify_hashes(receipt['object_inputs'], 'object bank training exports')
        for stage, bank in enumerate(receipt['object_banks'], 1):
            if bank['stage'] != stage:
                raise ValueError('object bank chain is out of order')
            verify_hashes({bank['path']: bank['sha256']}, 'completed object bank')
    if receipt.get('method') == 'ldmr':
        from .ldmr_sequence import verify_dependencies
        verify_dependencies(receipt)
    if receipt.get('method_id') and receipt['method_id'] != method_id(receipt.get('method', 'fine_tuning')):
        raise ValueError('prepared method contract changed')
    if receipt.get('root_manifest') and sha256(receipt['root_manifest']) != receipt['root_manifest_sha256']:
        raise ValueError('prepared native roots changed')
    for path, digest in receipt.get('method_source', {}).items():
        if sha256(path) != digest:
            raise ValueError('prepared method source changed')
    for entry in receipt.get('pseudo_artifacts', []):
        if sha256(entry['path']) != entry['sha256'] or sha256(entry['receipt']) != entry['receipt_sha256']:
            raise ValueError('prepared pseudo artifact changed')
    for path, digest in receipt['configs'].items():
        if sha256(path) != digest:
            raise ValueError('prepared config changed')
    for group in ('annotations', 'upstream_source'):
        for path, digest in receipt[group].items():
            if sha256(path) != digest:
                raise ValueError(f'prepared {group} changed')
    for path, digest in receipt['source'].items():
        if sha256(REFERENCE.parent/path) != digest:
            raise ValueError('prepared source changed')


def execute(output, gpus='0,1'):
    import torch
    from incremental.head_surgery import expand_checkpoint
    output = Path(output).resolve()
    receipt_path = output/'receipt.json'
    receipt = json.loads(receipt_path.read_text())
    if receipt['status'] != 'prepared_not_trained':
        raise ValueError('execution requires a fresh prepared run')
    if len(set(gpus.split(','))) != 2:
        raise ValueError('exactly two distinct GPUs required')
    backbone = Path(receipt['backbone'])
    if not backbone.is_file() or sha256(backbone) != receipt['backbone_sha256']:
        raise ValueError('missing or changed backbone; cannot launch')
    if sha256(backbone) != REFERENCE_BACKBONE_SHA256:
        raise ValueError('backbone does not match the audited reference release')
    verify_inputs(receipt)
    env = dict(os.environ)
    env['CUDA_VISIBLE_DEVICES'] = gpus
    env['OMP_NUM_THREADS'] = '8'
    env['PYTHONPATH'] = os.pathsep.join([str(REFERENCE.resolve()),
        str(REFERENCE.parent.parent.resolve()), receipt['upstream']])
    receipt['status'] = 'training'
    def save():
        receipt_path.write_text(json.dumps(receipt,indent=2)+'\n')
    save()
    method = receipt.get('method', 'fine_tuning')
    method_contract(method)
    previous = None
    try:
        if receipt.get('shared_stage1'):
            from .shared_stage1 import adopt
            inherited = adopt(receipt, output/'shared_stage1')
            receipt['stages'].append(inherited)
            previous = Path(inherited['checkpoint'])
            if method == 'tr3d_obj':
                publish_objects(output, 1, receipt)
            save()
        for stage in range(2 if previous else 1,7):
            verify_inputs(receipt)
            if previous and sha256(previous) != receipt["stages"][-1]["sha256"]:
                raise ValueError("previous checkpoint changed")
            work = output/f'stage{stage}'
            work.mkdir()
            if previous:
                expand_checkpoint(previous, stage-1, stage, work/'init_from_prev.pth', seed=0)
            config_path = output/f'stage{stage}.py'
            if method in ('pseudo', 'ldmr', 'tr3d_obj'):
                config_path = prepare_pseudo_stage(output, stage, receipt, previous, env, save)
            verify_inputs(receipt)
            command = [sys.executable, '-m', 'torch.distributed.run', '--standalone',
                '--nproc_per_node=2', str(Path(receipt['upstream'])/'tools/train.py'),
                str(config_path), '--launcher', 'pytorch']
            with (work/'driver.log').open('w') as log:
                subprocess.run(command, env=env, cwd=receipt['upstream'],
                               stdout=log, stderr=subprocess.STDOUT, check=True)
            previous = work/f"epoch_{stage_spec(stage)['epochs']}.pth"
            checkpoint = torch.load(previous, map_location='cpu')
            validate_completed(checkpoint.get('meta', {}), stage, method)
            if checkpoint['state_dict']['decoder.outs_cls.2.weight'].shape[0] != stage_spec(stage)['head_rows']:
                raise ValueError('final checkpoint head shape differs')
            receipt['stages'].append(dict(stage=stage, checkpoint=str(previous), sha256=sha256(previous)))
            save()
            if method == 'ldmr':
                from .ldmr_sequence import publish_bank
                publish_bank(output, stage, receipt, env, save)
            elif method == 'tr3d_obj':
                publish_objects(output, stage, receipt)
                save()

        receipt['status'] = 'training_complete_evaluation_pending'
    except Exception as exc:
        receipt.update(status='failed', error=repr(exc))
        raise
    finally:
        save()


def publish_objects(output, stage, receipt):
    from ldmr_unidet3d.dataset_objects import publish_bank
    banks = receipt['object_banks']
    if len(banks) != stage - 1:
        raise ValueError('object bank chain is incomplete')
    banks.append(publish_bank(receipt['exports'], stage, output/f'objects_stage{stage}.pkl',
                              previous=banks[-1] if banks else None, seed=receipt['seed']))


def prepare_pseudo_stage(output, stage, receipt, previous, env, save):
    """Collect from the completed teacher, then seal a runnable stage config."""
    from mmengine import Config
    from .pseudo_configuration import configure, current_training_points
    cfg = Config.fromfile(str(output/f'stage{stage}.py'))
    method = receipt.get('method', 'pseudo')
    options = None
    if stage > 1:
        collection = output/f'pseudo_stage{stage}'
        command = [sys.executable, '-m', 'torch.distributed.run', '--standalone',
            '--nproc_per_node=1', '--module', 'ldmr_cdcil.collect_pseudo',
            '--stage', str(stage), '--roots', receipt['root_manifest'],
            '--upstream', receipt['upstream'], '--checkpoint', str(previous),
            '--output', str(collection), '--teacher-method', method,
            '--seed', str(receipt['seed'])]
        with (output/f'collect_stage{stage}.log').open('w') as log:
            subprocess.run(command, env=dict(env, CUDA_VISIBLE_DEVICES=env['CUDA_VISIBLE_DEVICES'].split(',')[0]),
                           cwd=receipt['upstream'], stdout=log, stderr=subprocess.STDOUT, check=True)
        verify_inputs(receipt)
        report_path = collection/'receipt.json'
        report = json.loads(report_path.read_text())
        expected_teacher = receipt['stages'][-1]['sha256']
        if (report.get('status') != 'complete' or report.get('analysis_only') is not False
                or report.get('stage') != stage or report.get('teacher_method') != method
                or report.get('teacher_method_id') != method_id(method)
                or report.get('teacher_sha256') != expected_teacher
                or sha256(previous) != expected_teacher
                or report.get('full_training_scenes') != stage_spec(stage)['train_scenes']
                or report.get('collected_scenes') != stage_spec(stage)['train_scenes']):
            raise ValueError('pseudo collection does not match the complete preceding stage/current pool')
        options = dict(path=report['artifact'], artifact_sha256=report['artifact_sha256'],
            stage=stage, expected_points=current_training_points(cfg),
            teacher_sha256=expected_teacher, teacher_method=method)
        receipt.setdefault('pseudo_artifacts', []).append(dict(stage=stage, path=report['artifact'],
            sha256=report['artifact_sha256'], receipt=str(report_path), receipt_sha256=sha256(report_path)))
    if method == 'ldmr':
        from .ldmr_sequence import configure_stage
        configured = configure_stage(output, stage, receipt, cfg, options)
    elif method == 'tr3d_obj':
        from .pseudo_configuration import configure_objects
        banks = receipt['object_banks']
        if len(banks) != stage - 1:
            raise ValueError('object replay requires the complete preceding bank chain')
        configured = configure_objects(cfg, options, banks[-1] if banks else None)
    else:
        configured = configure(cfg, options)
    path = output/f'stage{stage}_{method}.py'
    if path.exists():
        raise ValueError('pseudo stage config already exists')
    configured.dump(str(path))
    receipt['configs'][str(path)] = sha256(path)
    save()
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--roots-json', required=True)
    parser.add_argument('--upstream', required=True)
    parser.add_argument('--backbone', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--gpus', default='0,1')
    parser.add_argument('--method', choices=['fine_tuning','pseudo','ldmr','tr3d_obj'], default='fine_tuning')
    parser.add_argument('--exports', help='full native training export manifest for LDMR')
    parser.add_argument('--legacy-python', help='original scene-bank runtime for LDMR')
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--shared-stage1', help='sealed compatible stage1 bundle; skips stage1 training')
    parser.add_argument('--evaluate', action='store_true',
                        help='after training, run two pooled passes on one GPU')
    args = parser.parse_args()
    if args.evaluate and not args.execute:
        parser.error('--evaluate requires --execute')
    prepare(json.loads(Path(args.roots_json).read_text()), args.upstream,
            args.backbone, args.output, args.seed, args.workers, args.method, args.exports, args.legacy_python)
    if args.shared_stage1:
        from .shared_stage1 import attach
        attach(Path(args.output)/'receipt.json', args.shared_stage1)
    if args.execute:
        execute(args.output, args.gpus)
        if args.evaluate:
            env = dict(os.environ)
            env['CUDA_VISIBLE_DEVICES'] = args.gpus.split(',')[0]
            env['PYTHONPATH'] = os.pathsep.join([str(REFERENCE.resolve()),
                str(REFERENCE.parent.parent.resolve()), str(Path(args.upstream).resolve())])
            subprocess.run([sys.executable, '-m', 'torch.distributed.run',
                '--standalone', '--nproc_per_node=1', '--module', 'ldmr_cdcil.evaluation',
                '--roots-json', str(Path(args.roots_json).resolve()),
                '--upstream', str(Path(args.upstream).resolve()),
                '--checkpoint', str(Path(args.output).resolve()/'stage6/epoch_160.pth'),
                '--output', str(Path(args.output).resolve()/'evaluation'),
                '--workers', str(args.workers), '--method', args.method,
                '--receipt', str(Path(args.output).resolve()/'receipt.json')], env=env, check=True)


if __name__ == '__main__':
    main()

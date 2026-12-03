#!/usr/bin/env python3
"""Run six native dataset increments with a fresh optimizer per stage.

Fine-tuning, pseudo labeling and TR3D_OBJ object replay use the native model.
Scene LDMR uses run_dataset_ldmr_sequence.py.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS.parent))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('host-python', 'upstream-root', 'roots-json', 'work-dir'):
        parser.add_argument('--' + arg, type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=180)
    parser.add_argument('--validation-interval', type=int, default=15)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--seed', type=int, default=200)
    parser.add_argument('--method', choices=['fine_tuning', 'pseudo', 'tr3d_obj'], default='fine_tuning')
    parser.add_argument('--exports-json', type=Path, help='six native data exports for object bank population')
    parser.add_argument('--target-mode', choices=['native', 'boxes'], default='native')
    parser.add_argument('--diagnostic-scene-limit', type=int,
                        help='per-annotation execution check; excluded from benchmarks')
    parser.add_argument('--save-ld-initialization', action='store_true')
    args = parser.parse_args()
    if bool(args.exports_json) != (args.method == 'tr3d_obj'):
        parser.error('--method tr3d_obj requires --exports-json')
    if args.exports_json:
        args.exports_json = args.exports_json.resolve()
    if args.method in ('pseudo', 'tr3d_obj') and args.target_mode != 'boxes':
        parser.error('pseudo method requires --target-mode boxes; use matched box targets for the fine-tuning control')
    if args.diagnostic_scene_limit is not None and args.diagnostic_scene_limit < 1:
        parser.error('diagnostic scene limit must be positive')
    from ldmr_unidet3d.dataset_protocol import DATASET_ORDER
    from ldmr_unidet3d.processes import run_managed
    from ldmr_unidet3d.sequence import sha256, verify_hashes
    if args.work_dir.exists():
        parser.error('work directory exists; refusing to overwrite')
    if (min(args.epochs, args.validation_interval, args.batch_size) < 1
            or args.workers < 0 or args.epochs % args.validation_interval):
        parser.error('invalid training schedule')
    for key in ('host_python', 'upstream_root', 'roots_json', 'work_dir'):
        setattr(args, key, getattr(args, key).absolute())
    roots = json.loads(args.roots_json.read_text())
    if set(roots) != set(DATASET_ORDER) or not all(Path(p).is_dir() for p in roots.values()):
        parser.error('roots JSON must identify all six prepared dataset directories')
    sources = list(TOOLS.parent.rglob('*.py')) + list((args.upstream_root/'unidet3d').glob('*.py'))
    sources.append(args.upstream_root/'configs/unidet3d_1xb8_scannet_s3dis_multiscan_3rscan_scannetpp_arkitscenes.py')
    sources.append(args.roots_json)
    sources += [TOOLS.parents[1] / 'mmdet3d/datasets/pseudo_label_utils.py',
                TOOLS.parents[1] / 'configs/incremental/scannet/tr3d_dynamic_head_s5_pseudo_memory_ld_design2_reviewing.py']
    if args.exports_json:
        exports = json.loads(args.exports_json.read_text())
        if set(exports) != set(DATASET_ORDER):
            parser.error('--exports-json must cover all six native domains')
        sources += [args.exports_json, TOOLS.parents[1] / 'mmdet3d/datasets/object_crop.py']
        sources += [Path(exports[domain]['train']) for domain in DATASET_ORDER]
    hashes = {str(p): sha256(p) for p in sources}
    args.work_dir.mkdir(parents=True, exist_ok=False)
    (args.work_dir/'source_hashes.json').write_text(json.dumps(hashes, indent=2)+'\n')
    (args.work_dir/'arguments.json').write_text(json.dumps(vars(args), default=str, indent=2)+'\n')
    state = dict(status='running', pid=os.getpid(), method=args.method,
                 diagnostic_scene_limit=args.diagnostic_scene_limit,
                 order=DATASET_ORDER, completed_stages=[], commands=[], final_metrics={})

    if args.method == 'tr3d_obj':
        state['bank_population'] = 'full_native_training_exports'

    def save():
        state['updated_utc'] = datetime.now(timezone.utc).isoformat()
        temp = args.work_dir/'.status.tmp'
        temp.write_text(json.dumps(state, indent=2)+'\n')
        temp.replace(args.work_dir/'status.json')

    previous = None
    previous_config = None
    bank = bank_receipt = None
    def execute(command, entry):
        state['commands'].append(entry)
        save()
        env = dict(os.environ)
        env.pop('PYTHONPATH', None)
        with open(entry['log'], 'wb') as log:
            def started(pid):
                entry['pid'] = pid
                save()
            entry['returncode'] = run_managed(command, stdout=log, env=env, on_started=started)
        save()
        if entry['returncode']:
            raise RuntimeError(f'command failed; see {entry["log"]}')
        verify_hashes(hashes, 'source')
    try:
        save()
        for stage, dataset in enumerate(DATASET_ORDER, 1):
            verify_hashes(hashes, 'source')
            if bank_receipt:
                verify_hashes(state['artifact_hashes'][str(stage - 1)], 'preceding object stage')
            output = args.work_dir/f'stage_{stage}_{dataset}'
            pseudo = None
            if args.method in ('pseudo', 'tr3d_obj') and stage > 1:
                pseudo = args.work_dir/f'stage_{stage}_pseudo.json'
                teacher = list(map(str, [args.host_python, TOOLS/'generate_dataset_pseudo.py',
                    '--upstream-root', args.upstream_root, '--roots-json', args.roots_json,
                    '--teacher-config', previous_config, '--checkpoint', previous,
                    '--stage', stage, '--seed', args.seed, '--output', pseudo]))
                if args.diagnostic_scene_limit is not None:
                    teacher += ['--diagnostic-scene-limit', str(args.diagnostic_scene_limit)]
                execute(teacher, dict(stage=stage, kind='teacher', argv=teacher,
                    log=str(args.work_dir/f'stage_{stage}_teacher.log')))
            command = list(map(str, [args.host_python, TOOLS/'train_dataset_stage.py',
                '--upstream-root', args.upstream_root, '--roots-json', args.roots_json,
                '--work-dir', output, '--stage', stage, '--epochs', args.epochs,
                '--validation-interval', args.validation_interval,
                '--batch-size', args.batch_size, '--workers', args.workers, '--seed', args.seed,
                '--method', args.method, '--target-mode', args.target_mode]))
            if bank_receipt:
                command += ['--object-bank', str(bank_receipt)]
            if previous:
                command += ['--previous-checkpoint', str(previous)]
            if args.save_ld_initialization:
                command += ['--save-ld-initialization']
            if pseudo:
                command += ['--pseudo-labels', str(pseudo)]
            if args.diagnostic_scene_limit is not None:
                command += ['--diagnostic-scene-limit', str(args.diagnostic_scene_limit)]
            entry = dict(stage=stage, dataset=dataset, argv=command,
                         log=str(args.work_dir/f'stage_{stage}.log'))
            execute(command, entry)
            previous = output/f'epoch_{args.epochs}.pth'
            previous_config = output/'resolved_stage.py'
            metrics = output/'final_metrics.json'
            if not previous.is_file() or not metrics.is_file():
                raise ValueError('completed stage lacks final checkpoint or metrics')
            state['final_metrics'][str(stage)] = json.loads(metrics.read_text())
            state.setdefault('artifact_hashes', {})[str(stage)] = {
                str(p): sha256(p) for p in (previous, metrics, output/'resolved_stage.py', output/'provenance.json')}
            if args.method == 'tr3d_obj':
                if pseudo:
                    state['artifact_hashes'][str(stage)].update({
                        str(pseudo): sha256(pseudo),
                        str(output / 'loaded_initialization.json'): sha256(output / 'loaded_initialization.json')})
                from ldmr_unidet3d.dataset_objects import publish_bank
                bank = publish_bank(args.exports_json, stage, output / 'objects.pkl',
                                    previous=bank, seed=args.seed)
                bank_receipt = output / 'object_bank.json'
                with bank_receipt.open('x') as stream:
                    json.dump(bank, stream, indent=2)
                state['artifact_hashes'][str(stage)].update({
                    bank['path']: bank['sha256'], str(bank_receipt): sha256(bank_receipt)})
            state['completed_stages'].append(stage)
            save()
        state['status'] = 'complete'
    except BaseException as exc:
        state.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        save()


if __name__ == '__main__':
    from ldmr_unidet3d.processes import termination_handler
    with termination_handler():
        main()

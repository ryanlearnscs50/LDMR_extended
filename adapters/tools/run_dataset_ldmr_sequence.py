#!/usr/bin/env python3
"""Run six native online LDMR stages; launch detached.

Uses the native Python for training/observations and legacy Python for original
SceneMemoryBank updates. Full official training is the default; diagnostic
limits must be explicit and never supply benchmark accuracy evidence.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import pickle
import sys

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS.parent))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('host-python','legacy-python','upstream-root','roots-json','exports-json','work-dir'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--diagnostic-scene-limit', type=int)
    parser.add_argument('--backend',choices=['unidet3d','tr3d'],default='unidet3d')
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--validation-interval', type=int)
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--zero-gradient-bbox-exp', action='store_true')
    parser.add_argument('--repeats',type=int,default=15)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--budget', type=int, default=120)
    parser.add_argument('--seed', type=int, default=200)
    parser.add_argument('--plan-only', action='store_true', help='write CPU plan; execute no native commands')
    parser.add_argument('--import-stage1',type=Path,help='sealed recovered full stage-one import receipt')
    parser.add_argument('--import-stage1-sha256')
    parser.add_argument('--import-prefix', type=Path)
    parser.add_argument('--import-prefix-sha256')
    args = parser.parse_args()
    if bool(args.import_prefix) != bool(args.import_prefix_sha256) or (args.import_prefix and args.import_stage1):
        parser.error('prefix import requires receipt/hash and excludes stage1 import')
    if bool(args.import_stage1) != bool(args.import_stage1_sha256):
        parser.error('stage1 import requires receipt and SHA256')
    args.epochs = args.epochs if args.epochs is not None else (12 if args.backend=='tr3d' else 180)
    args.batch_size = args.batch_size if args.batch_size is not None else (4 if args.backend=='tr3d' else 8)
    from ldmr_unidet3d.dataset_protocol import DATASET_ORDER, DatasetIncrementalProtocol
    from ldmr_unidet3d.dataset_ldmr_sequence import operations, run_stages, audit_sequence
    from ldmr_unidet3d.processes import run_managed
    from ldmr_unidet3d.reviewing import review_boundaries
    from ldmr_unidet3d.sequence import sha256, verify_hashes
    args.validation_interval = args.validation_interval or (1 if args.diagnostic_scene_limit is not None or args.backend=='tr3d' else 15)
    if (min(args.epochs,args.batch_size,args.budget,args.validation_interval,args.repeats) < 1
            or args.workers < 0 or args.epochs % args.validation_interval
            or (args.diagnostic_scene_limit is not None and args.diagnostic_scene_limit < 1)):
        parser.error('invalid schedule or budget')
    if args.backend=='tr3d' and args.diagnostic_scene_limit is not None:
        parser.error('TR3D LDMR uses full official native data')
    for key,value in vars(args).items():
        if isinstance(value,Path):
            # Resolving a venv's interpreter symlink bypasses its pyvenv.cfg.
            setattr(args,key,value.absolute() if key in ('host_python','legacy_python') else value.resolve())
    if args.work_dir.exists():
        parser.error('work directory exists; refusing to overwrite')
    roots = json.loads(args.roots_json.read_text())
    exports = json.loads(args.exports_json.read_text())
    if set(roots) != set(DATASET_ORDER) or set(exports) != set(DATASET_ORDER):
        parser.error('roots and exports must cover all six native domains')
    if not all(Path(p).is_dir() for p in roots.values()):
        parser.error('missing native data root')
    for python in (args.host_python,args.legacy_python):
        if not python.is_file() or not os.access(python,os.X_OK):
            parser.error('native and legacy interpreters must be executable')
    # Seal official exports and their annotation inputs before creating output.
    inputs = {str(p):sha256(p) for p in (args.roots_json,args.exports_json)}
    protocol = None
    for domain in DATASET_ORDER:
        for split in ('train','val'):
            path = Path(exports[domain][split]).resolve()
            payload = pickle.loads(path.read_bytes())
            protocol = protocol or DatasetIncrementalProtocol(payload['dataset_classes'])
            if (payload['dataset'] != domain or payload['split'] != split
                    or payload['protocol_id'] != protocol.identity
                    or tuple(payload['global_classes']) != protocol.global_classes
                    or {d:tuple(v) for d,v in payload['dataset_classes'].items()} != protocol.classes):
                raise ValueError('LDMR sequence needs matching official native exports')
            inputs[str(path)] = sha256(path)
            inputs.update(payload['annotations_sha256'])
    # Avoid historical/generated data and environment trees under repo. The
    # maintained adapters and legacy scorer/bank dependencies are pinned.
    sources = list(TOOLS.parent.rglob('*.py'))
    sources += list((TOOLS.parents[1]/'mmdet3d').rglob('*.py'))
    sources += list((TOOLS.parents[1]/'tools/incremental_scene').rglob('*.py'))
    sources += list((TOOLS.parents[1]/'configs').rglob('*.py'))
    sources += list((args.upstream_root/'unidet3d').rglob('*.py'))
    sources += [args.upstream_root/'configs/unidet3d_1xb8_scannet_s3dis_multiscan_3rscan_scannetpp_arkitscenes.py']
    hashes = {str(p.resolve()):sha256(p) for p in sources}
    verify_hashes(inputs,'native sequence inputs')
    settings = dict(vars(args),tools=TOOLS)
    plan = dict(method='ldmr',backend=args.backend,scope=('six-domain online detector diagnostic; AP excluded from benchmarks'
        if args.diagnostic_scene_limit is not None else 'six-domain full-data online LDMR training; admission requires completed evidence'),
        protocol_id=protocol.identity,order=list(DATASET_ORDER),
        steps=review_boundaries(args.epochs),
        operations=[dict(stage=s,dataset=d,kinds=operations(s)) for s,d in enumerate(DATASET_ORDER,1)])
    imported = None
    if args.import_stage1:
        from ldmr_unidet3d.dataset_stage1_import import prepare_stage1_import
        imported = prepare_stage1_import(args.import_stage1, args.import_stage1_sha256, settings, hashes, inputs)
        plan['imported_stage1'] = imported
        plan['operations'] = [op for op in plan['operations'] if op['stage'] > 1]
    prefix = None
    if args.import_prefix:
        from ldmr_unidet3d.dataset_prefix_import import prepare_prefix_import
        prefix = prepare_prefix_import(args.import_prefix, args.import_prefix_sha256, settings, hashes, inputs)
        plan['imported_prefix'] = prefix
        plan['operations'] = [op for op in plan['operations'] if op['stage'] > 2]
    args.work_dir.mkdir(parents=True,exist_ok=False)
    for name,payload in [('arguments',settings),('plan',plan),('source_hashes',hashes),('input_hashes',inputs)]:
        (args.work_dir/(name+'.json')).write_text(json.dumps(payload,default=str,indent=2)+'\n')
    if args.plan_only:
        print(json.dumps(plan,indent=2))
        return
    state = dict(status='running',method='ldmr',pid=os.getpid(),order=list(DATASET_ORDER),
        diagnostic_scene_limit=args.diagnostic_scene_limit,completed_stages=[],
        commands=[],artifact_hashes={},final_metrics={})
    if imported is not None:
        state['imported_stage1'] = imported

    if prefix is not None:
        state['imported_prefix'] = prefix

    def save():
        state['updated_utc'] = datetime.now(timezone.utc).isoformat()
        temp = args.work_dir/'.status.tmp'
        temp.write_text(json.dumps(state,indent=2)+'\n')
        temp.replace(args.work_dir/'status.json')

    def verify():
        verify_hashes(hashes,'LDMR frozen source')
        verify_hashes(inputs,'LDMR native inputs')

    def execute(argv,stage,kind):
        verify()
        entry = dict(argv=argv,stage=stage,kind=kind,
            log=str(args.work_dir/f'stage_{stage}_{kind}.log'))
        state['commands'].append(entry)
        save()
        env = dict(os.environ,OMP_NUM_THREADS='2')
        env.pop('PYTHONPATH',None)
        with open(entry['log'],'wb') as log:
            def started(pid):
                entry['pid'] = pid
                save()
            entry['returncode'] = run_managed(argv,stdout=log,env=env,on_started=started)
        save()
        if entry['returncode']:
            raise RuntimeError(f'LDMR {kind} stage {stage} failed; see {entry["log"]}')
        verify()

    def completed(stage,artifacts,metrics):
        state['completed_stages'].append(stage)
        state['artifact_hashes'][str(stage)] = artifacts
        state['final_metrics'][str(stage)] = metrics
        save()

    try:
        save()
        run_stages(settings,execute,completed,imported_stage1=imported,imported_prefix=prefix)
        verify()
        state['status'] = 'complete'
        save()
        # Only the immutable final receipt is accepted as six-stage evidence;
        # a transient complete status without this receipt is insufficient.
        report = audit_sequence(args.work_dir)
        (args.work_dir/'acceptance.json').write_text(json.dumps(report,indent=2)+'\n')
    except BaseException as exc:
        state.update(status='failed',error=f'{type(exc).__name__}: {exc}')
        save()
        raise


if __name__ == '__main__':
    from ldmr_unidet3d.processes import termination_handler
    with termination_handler():
        main()

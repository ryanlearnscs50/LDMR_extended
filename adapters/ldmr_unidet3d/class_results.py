"""Seal full ScanNet35 class results after checkpoint and metric audits.

Sealing rechecks trained artifacts and data. Rendering later rechecks the small
bound evidence files, rather than reading all detector weights/data every time.
"""
import hashlib
import json
import math
from pathlib import Path
import pickle

from .data import stage_records
from .protocol import class_protocol
from .reviewing import review_boundaries
from .stage_schedule import stage_epochs, stage_ld_epochs, original_sun_passes
from .sequence import sha256, stage_directory, stage_operations, verify_hashes, verify_stage

KIND = 'audited full class-incremental training'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def describe(run, checkpoint_audit, metric_audit):
    run, checkpoint_audit, metric_audit = map(Path, (run, checkpoint_audit, metric_audit))
    args = json.loads((run/'arguments.json').read_text())
    state = json.loads((run/'status.json').read_text())
    weights = json.loads(checkpoint_audit.read_text())
    metrics = json.loads(metric_audit.read_text())
    protocol = class_protocol(args['stage_setting'])
    sun = getattr(protocol,'dataset','scannet') == 'sunrgbd'
    train_count,val_count=(5285,5050) if sun else (1201,312)
    total = len(protocol.stages)
    schedule = [stage_epochs(args, stage) for stage in range(1, total+1)]
    expected_schedule = original_sun_passes(protocol.stage_setting) if sun and args.get('stage_epochs') is not None else [180]*total
    require((args.get('last_stage') or total) == total and schedule == expected_schedule
            and args.get('validation_interval') == 15 and args.get('target_mode') == 'boxes',
            'class result requires the complete declared box-target stage schedule')
    require(state['status'] == 'complete' and state['completed_stages'] == list(range(1,total+1))
            and state['protocol_id'] == protocol.identity
            and state['memory_mode'] == args['memory_mode'], 'class training is incomplete or mismatched')
    from .recovered_base import validate_commands
    validate_commands(state, args, total)
    require(type(args.get('batch_size')) is int and args['batch_size'] > 0,
            'class result requires an explicit positive batch size')
    if total == 1:
        require(protocol.stage_setting in ('scannet35_joint_freqorder', 'sunrgbd40_joint_freqorder')
                and args.get('recipe') == 'joint' and args['memory_mode'] == 'none'
                and args.get('pseudo') is False and not args.get('reviewing')
                and args.get('ld_epochs') is None, 'joint result requires all classes and no incremental method')
        method = 'Joint Training'
    elif args['memory_mode'] == 'scene':
        require(args.get('recipe') == 'ldmr' and args.get('pseudo') is True
                and args.get('reviewing') is True and args.get('scene_budget') == (528 if sun else 120)
                and args.get('ld_epochs') == review_boundaries(schedule[0], protocol.stage_setting),
                'scene result is not the named LDMR class recipe')
        method = 'LDMR'
    else:
        require(args['memory_mode'] == 'none' and not args.get('reviewing')
                and args.get('ld_epochs') is None and args.get('recipe', 'custom') in ('custom', 'fine_tuning', 'pseudo')
                and type(args.get('pseudo', False)) is bool,
                'unsupported class benchmark method')
        if args.get('recipe') in ('fine_tuning', 'pseudo'):
            require(args.get('pseudo') == (args['recipe'] == 'pseudo'),
                    'baseline recipe and pseudo setting disagree')
        method = 'Pseudo labeling' if args.get('pseudo', False) else 'Fine-tuning'
    for report in (weights, metrics):
        require(Path(report['run']).resolve() == run.resolve()
                and report['protocol_id'] == protocol.identity
                and report['memory_mode'] == args['memory_mode']
                and [s['stage'] for s in report['stages']] == list(range(1,total+1)),
                'audit run/protocol/stage/method mismatch')
    require(weights.get('input_files_verified') is True and weights.get('source_files_match_now') is True
            and not weights.get('changed_or_missing_sources'), 'checkpoint audit lacks source/input acceptance')
    for stage, evidence in enumerate(weights['stages'], 1):
        require(evidence.get('finite_model_and_optimizer') is True
                and evidence.get('epoch') == schedule[stage-1],
                'checkpoint audit lacks complete finite training')
        if stage > 1:
            require(evidence.get('learned_weight_transfer_exact') is True
                    and evidence.get('loaded_initialization_verified') is True,
                    'checkpoint audit lacks actual loaded stage transfer')
    full = {}
    for split, count in (('train',train_count), ('val',val_count)):
        path = Path(args[split+'_info'])
        payload = pickle.loads(path.read_bytes())  # trusted local full metadata
        meta = payload['metainfo']
        require('ldmr_stage' not in meta and meta.get('ldmr_protocol_id') == protocol.identity
                and tuple(meta.get('classes', ())) == protocol.names
                and len(payload['data_list']) == count, 'class result requires the full official split')
        rows = payload['data_list']
        ids = [r['sample_idx'] for r in rows]
        require(len(set(ids)) == count, 'duplicate full-split class scene identities')
        stage_records(rows, protocol, total, evaluation=True)
        full[split] = rows
    require(not {r['sample_idx'] for r in full['train']} & {r['sample_idx'] for r in full['val']},
            'class training and validation identities overlap')
    scene_counts = []
    for stage, evidence in enumerate(metrics['stages'], 1):
        count = len(stage_records(full['val'], protocol, stage, evaluation=True))
        scene_counts.append(count)
        records = evidence['validations']
        require([r['epoch'] for r in records] == list(range(15,schedule[stage-1]+1,15))
                and all(r['validation_scenes'] == count for r in records),
                'metric audit validation coverage or schedule mismatch')
    final = metrics['stages'][-1]['validations'][-1]['metrics']
    means = {}
    for threshold in ('0.25','0.50'):
        suffix = '_AP_'+threshold
        require({k[:-len(suffix)] for k in final if k.endswith(suffix)} == set(protocol.names),
                'final class result must cover every protocol class')
        values = [final[name+suffix] for name in protocol.names]
        value = final['mAP_'+threshold]
        require(all(type(v) in (int,float) and math.isfinite(v) and 0 <= v <= 1 for v in values+[value])
                and abs(sum(values)/len(protocol.names)-value) < 1e-7, 'invalid final class AP mean')
        means['mAP_'+threshold] = value
    initialization = {}
    if args.get('stage_epochs') is not None:
        initialization['stage_epochs'] = schedule
    if state.get('imported_base'):
        provenance = state['imported_base']
        require(weights.get('imported_base_verified') is True,
                'checkpoint audit lacks shared-base provenance verification')
        initialization['shared_base'] = dict(donor_run=provenance['donor_run'],
            checkpoint_sha256=provenance['checkpoint_sha256'],
            donor_source_hashes=provenance['donor_source_hashes'],
            interpretation=provenance['interpretation'])
    if state.get('recovered_base'):
        require(weights.get('recovered_base_verified') is True, 'checkpoint audit lacks recovered-base verification')
        p = state['recovered_base']
        initialization['recovered_base'] = {key:p[key] for key in ('receipt', 'receipt_sha256', 'original_run', 'checkpoint_sha256', 'changed_existing_files', 'interpretation')}
    return dict(version=1, status='complete', **initialization,
                task='class_joint_training' if total == 1 else 'class_incremental', backbone='UniDet3D',
                dataset='SUN40' if sun else 'ScanNet35', method=method, stage_setting=protocol.stage_setting,
                stage_count=total, protocol_id=protocol.identity, epochs=args['epochs'],
                batch_size=args['batch_size'], seed=args['seed'], train_scenes=train_count,
                val_scenes=val_count, validation_scenes_by_stage=scene_counts, final_metrics=means,
                run=str(run.resolve()), checkpoint_audit=str(checkpoint_audit.resolve()),
                metric_audit=str(metric_audit.resolve()))


def seal_result(run, checkpoint_audit, metric_audit):
    result = describe(run, checkpoint_audit, metric_audit)
    run = Path(run)
    args = json.loads((run/'arguments.json').read_text())
    state = json.loads((run/'status.json').read_text())
    from .base_import import verify_imported_base
    verify_imported_base(state)
    from .recovered_base import verify_recovered_base
    verify_recovered_base(state)
    for name in ('source_hashes','input_hashes'):
        verify_hashes(json.loads((run/(name+'.json')).read_text()), 'class '+name)
    inputs = json.loads((run/'input_hashes.json').read_text())
    require(all(inputs.get(str(Path(args[s+'_info']).absolute())) == sha256(args[s+'_info'])
                for s in ('train','val')), 'full class metadata is not bound to the training inputs')
    weights = json.loads(Path(checkpoint_audit).read_text())
    for stage in range(1,result['stage_count']+1):
        verify_stage(run,state,stage,stage_epochs(args,stage),args['memory_mode'],result['stage_count'],
                     args.get('pseudo',False),stage_ld_epochs(args,stage),args.get('reviewing',False))
        path = stage_directory(run,stage,state)/f'training/epoch_{stage_epochs(args,stage)}.pth'
        require(sha256(path) == weights['stages'][stage-1]['checkpoint_sha256'],
                'trained checkpoint differs from the finite-state audit')
    metric_evidence = json.loads(Path(metric_audit).read_text())['evidence_sha256']
    verify_hashes(metric_evidence,'class validation evidence')
    paths = [run/(n+'.json') for n in ('arguments','status','source_hashes','input_hashes')]
    paths += [Path(checkpoint_audit),Path(metric_audit)]
    paths += [Path(args[s+'_info']) for s in ('train','val')]
    result['evidence_sha256'] = dict(metric_evidence, **{str(p.resolve()):sha256(p) for p in paths})
    return result


def validate_result(result):
    require(result.get('version') == 1 and result.get('status') == 'complete',
            'class result receipt is incomplete')
    verify_hashes(result.get('evidence_sha256'), 'class result evidence')
    expected = describe(result['run'],result['checkpoint_audit'],result['metric_audit'])
    run = Path(result['run'])
    args = json.loads((run/'arguments.json').read_text())
    paths = [run/(n+'.json') for n in ('arguments','status','source_hashes','input_hashes')]
    paths += [Path(result['checkpoint_audit']),Path(result['metric_audit'])]
    paths += [Path(args[s+'_info']) for s in ('train','val')]
    logs = json.loads(Path(result['metric_audit']).read_text())['evidence_sha256']
    required = set(logs) | {str(p.resolve()) for p in paths}
    require(set(result['evidence_sha256']) == required
            and all(result['evidence_sha256'][p] == v for p,v in logs.items()),
            'class receipt evidence inventory differs from its audits')
    require(set(result) == set(expected) | {'evidence_sha256'}
            and all(result[k] == v for k,v in expected.items()), 'class result receipt disagrees with its audits')
    return expected


def validate_table_cell(entry, root):
    """Verify one Week 6 class-table percentage against its sealed receipt."""
    metrics = {'1A': 'mAP_0.25', '1B': 'mAP_0.50'}
    require(entry['kind'] == KIND and entry['table'] in metrics,
            'expected an audited class benchmark table cell')
    root = Path(root).resolve()
    path = (root / entry['source']).resolve()
    require(root in path.parents and 'diagnostic' not in path.parts
            and 'diagnostic' not in path.name, 'expected local full-run evidence')

    def check_diagnostic(record):
        require(record.get('diagnostic_scene_limit') is None,
                'diagnostic results cannot populate benchmark cells')
        return record

    raw = path.read_bytes()
    result = validate_result(json.loads(raw, object_hook=check_diagnostic))
    dataset = 'SUN' if result['dataset'] == 'SUN40' else 'ScanNetV2'
    stages = (3, 5, 10) if result['task'] == 'class_joint_training' else (result['stage_count'],)
    columns = {f'{dataset} {stage}-stg' for stage in stages}
    require(entry['backbone'] == result['backbone'] and entry['method'] == result['method']
            and entry['result'] == 'New' and entry['column'] in columns,
            'class benchmark cell differs from its audited task/method')
    measured = result['final_metrics'][metrics[entry['table']]]
    value = entry['value']
    require(type(value) in (float, int) and 0 <= value <= 100
            and math.isclose(value, 100 * measured, abs_tol=1e-8, rel_tol=1e-10),
            'benchmark cell disagrees with its evaluation evidence')
    return dict(source=entry['source'], sha256=hashlib.sha256(raw).hexdigest(), kind=KIND)

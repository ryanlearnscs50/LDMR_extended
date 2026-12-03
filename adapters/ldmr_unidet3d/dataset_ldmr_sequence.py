"""Six-domain online LDMR orchestration, separate from benchmark admission.

All subprocesses run through an owning supervisor. Each accepted stage is
sealed before it can supply the next teacher, replay seats or detector weights.
"""
import json
from pathlib import Path

from .dataset_protocol import DATASET_ORDER
from .sequence import sha256, verify_hashes


OPERATIONS = ('prepare', 'context', 'train', 'audit', 'bank')


def operations(stage):
    return (('teacher',) if stage > 1 else ()) + OPERATIONS


def run_stages(settings, execute, completed, imported_stage1=None, imported_prefix=None):
    """Run all six stages; callbacks persist subprocess and accepted-stage state.

    execute(argv, stage, kind) must raise on failure. No later command or stage
    completion callback runs after an error. Hashes are checked again before
    each command, including those consuming a preceding published bank.
    """
    limit = settings.get('diagnostic_scene_limit')
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError('diagnostic scene limit must be positive when specified')
    limited = ['--diagnostic-scene-limit', limit] if limit is not None else []
    diagnostic = ['--diagnostic'] if limit is not None else []
    if (any(type(settings[k]) is not int or settings[k] < 1
            for k in ('epochs', 'batch_size', 'budget'))
            or type(settings['workers']) is not int or settings['workers'] < 0):
        raise ValueError('invalid LDMR schedule or bank budget')
    from .reviewing import review_boundaries
    steps = review_boundaries(settings['epochs'])
    root = Path(settings['work_dir'])
    tools = Path(settings['tools'])
    tr3d = settings.get('backend','unidet3d') == 'tr3d'
    if tr3d and limit is not None:
        raise ValueError('TR3D online LDMR uses full native data')
    legacy = settings['legacy_python']
    native = legacy if tr3d else settings['host_python']
    upstream, roots, exports = (settings[k] for k in ('upstream_root', 'roots_json', 'exports_json'))
    empty = root / 'empty_replay.json'
    with empty.open('x') as stream:
        stream.write('[]\n')
    previous = previous_config = previous_bank = None
    accepted = {}
    if imported_prefix is not None:
        if imported_stage1 is not None:
            raise ValueError('stage1 and prefix imports are mutually exclusive')
        from .dataset_prefix_import import prepare_prefix_import
        checked = prepare_prefix_import(settings.get('import_prefix'), settings.get('import_prefix_sha256'),
            settings, json.loads((root/'source_hashes.json').read_text()),
            json.loads((root/'input_hashes.json').read_text()))
        if checked != imported_prefix:
            raise ValueError('imported prefix descriptor changed')
        for number in ('1', '2'):
            descriptor = checked['stages'][number]
            output = Path(descriptor['stage_directory'])
            accepted[number] = descriptor['artifact_hashes']
            completed(int(number), accepted[number], json.loads((output/'final_metrics.json').read_text()))
        previous = output / f'epoch_{settings["epochs"]}.pth'
        previous_config = output / 'resolved_stage.py'
        previous_bank = Path(checked['stages']['2']['bank_directory'])
    elif settings.get('import_prefix') or settings.get('import_prefix_sha256'):
        raise ValueError('prefix import was requested but not verified')
    if imported_stage1 is not None:
        from .dataset_stage1_import import prepare_stage1_import
        checked = prepare_stage1_import(settings.get('import_stage1'), settings.get('import_stage1_sha256'),
            settings, json.loads((root/'source_hashes.json').read_text()),
            json.loads((root/'input_hashes.json').read_text()))
        if checked != imported_stage1:
            raise ValueError('imported stage1 descriptor changed')
        output = Path(checked['stage_directory'])
        previous = output / f'epoch_{settings["epochs"]}.pth'
        previous_config = output / 'resolved_stage.py'
        previous_bank = Path(checked['bank_directory'])
        accepted['1'] = checked['artifact_hashes']
        completed(1, accepted['1'], json.loads((output/'final_metrics.json').read_text()))
    elif settings.get('import_stage1') or settings.get('import_stage1_sha256'):
        raise ValueError('stage1 import was requested but not verified')
    for stage, domain in enumerate(DATASET_ORDER, 1):
        if imported_prefix is not None and stage <= 2:
            continue
        if stage == 1 and imported_stage1 is not None:
            continue
        output = root / f'stage_{stage}_{domain}'
        bank = root / f'bank_{stage}'
        config = root / f'stage_{stage}_seed.py'
        context = root / f'context_{stage}'
        pseudo = root / f'stage_{stage}_pseudo.json'
        replay = previous_bank / 'replay_seats.json' if previous_bank else empty

        def run(kind, python, script, *args):
            for hashes in accepted.values():
                verify_hashes(hashes, 'accepted LDMR stage')
            execute(list(map(str, [python, tools / script, *args])), stage, kind)

        if stage > 1:
            teacher_inputs = ['--exports-json',exports] if tr3d else ['--upstream-root',upstream,'--roots-json',roots]
            run('teacher', native, 'generate_tr3d_dataset_pseudo.py' if tr3d else 'generate_dataset_pseudo.py',
                *teacher_inputs,
                '--teacher-config', previous_config, '--checkpoint', previous,
                '--stage', stage, '--seed', settings['seed'], '--output', pseudo, *limited)
        common = ['--exports-json',exports] if tr3d else ['--upstream-root',upstream,'--roots-json',roots]
        args = [*common,
                '--output', config, '--stage', stage, '--epochs', settings['epochs']]
        if tr3d:
            args += ['--repeats',settings['repeats'],'--batch-size',settings['batch_size'],'--workers',settings['workers']]
        if previous:
            args += ['--previous-checkpoint', previous, '--pseudo-labels', pseudo]
        run('prepare', native, 'prepare_tr3d_dataset_ldmr_stage.py' if tr3d else 'prepare_dataset_ldmr_stage.py', *args)
        context_inputs = [] if tr3d else ['--roots-json',roots,'--upstream-root',upstream]
        run('context', native, 'collect_tr3d_dataset_ld.py' if tr3d else 'collect_dataset_ld.py', '--config', config,
            '--exports-json', exports, *context_inputs,
            '--output', context, '--replay-seats', replay, '--seed', settings['seed'],
            *limited, '--preflight-only')
        args = [*common,
            '--context', context / 'context.json', '--context-sha256', sha256(context / 'context.json'),
            '--replay-seats', replay, '--work-dir', output, '--stage', stage,
            '--epochs', settings['epochs'], '--batch-size', settings['batch_size'],
            '--workers', settings['workers'], '--seed', settings['seed'], *diagnostic]
        if tr3d:
            args += ['--method','ldmr','--repeats',settings['repeats']]
            if settings.get('zero_gradient_bbox_exp'):
                args += ['--zero-gradient-bbox-exp']
        else:
            args += ['--validation-interval',settings.get('validation_interval',1 if limit is not None else 15)]
        if previous:
            args += ['--previous-checkpoint', previous, '--pseudo-labels', pseudo]
        run('train', native, 'train_tr3d_dataset_stage.py' if tr3d else 'train_dataset_ldmr_stage.py', *args)
        run('audit', native, 'audit_dataset_ldmr_stage.py', output, '--output', output / 'acceptance.json', *diagnostic)
        audit = json.loads((output / 'acceptance.json').read_text())
        collection = output / 'dataset_ld'
        if (audit.get('status') != 'passed' or audit.get('stage') != stage
                or audit.get('steps') != steps
                or audit.get('checkpoint_sha256') != sha256(output / f'epoch_{settings["epochs"]}.pth')
                or audit.get('collection_complete_sha256') != sha256(collection / 'complete.json')):
            raise ValueError('native LDMR audit differs from requested stage/checkpoint/collection')
        args = ['--exports-json', exports, '--collection', collection,
            '--collection-sha256', sha256(collection / 'complete.json'),
            '--output', bank, '--stage', stage, '--budget', settings['budget'],
            '--seed', settings['seed'], *diagnostic, '--expected-steps', *steps]
        if previous_bank:
            args += ['--previous', previous_bank, '--previous-sha256', sha256(previous_bank / 'complete.json')]
        run('bank', legacy, 'update_dataset_bank.py', *args)
        # Preserve the entire training evidence, including all review
        # decisions and observation weights, not just completion flags.
        paths = list(output.rglob('*')) + list(bank.rglob('*')) + list(context.rglob('*')) + [config]
        if stage > 1:
            paths.append(pseudo)
        hashes = {str(p.resolve()): sha256(p) for p in paths if p.is_file()}
        accepted[str(stage)] = hashes
        completed(stage, hashes, json.loads((output / 'final_metrics.json').read_text()))
        previous = output / f'epoch_{settings["epochs"]}.pth'
        previous_config = output / 'resolved_stage.py'
        previous_bank = bank
    return accepted


def audit_sequence(directory, *, accepted_prefix=None):
    """Check all six native audits, immutable evidence and original bank chain.

    Stage audits perform detector/optimizer/loaded-state checks in the native
    runtime; bank publication reloads each state using the original legacy bank.
    This final read-only seal checks that the exact audited chain is complete.
    """
    root = Path(directory).resolve()
    state = json.loads((root / 'status.json').read_text())
    settings = json.loads((root / 'arguments.json').read_text())
    limit = settings.get('diagnostic_scene_limit')
    diagnostic = limit is not None
    end = 6 if accepted_prefix is None else accepted_prefix
    if accepted_prefix is not None and (type(end) is not int or end != 2):
        raise ValueError('only the completed two-stage recovery prefix is supported')
    if (state.get('status') != ('complete' if accepted_prefix is None else 'failed') or state.get('completed_stages') != list(range(1, end + 1))
            or state.get('method') != 'ldmr'
            or (diagnostic and (type(limit) is not int or limit < 1))):
        raise ValueError('six-stage LDMR sequence is incomplete')
    imported = state.get('imported_stage1')
    if imported is not None:
        from .dataset_stage1_import import prepare_stage1_import
        checked = prepare_stage1_import(settings.get('import_stage1'), settings.get('import_stage1_sha256'),
            settings, json.loads((root/'source_hashes.json').read_text()),
            json.loads((root/'input_hashes.json').read_text()))
        if checked != imported or state['artifact_hashes'].get('1') != checked['artifact_hashes']:
            raise ValueError('imported dataset stage1 evidence differs')
    elif settings.get('import_stage1') or settings.get('import_stage1_sha256'):
        raise ValueError('missing imported dataset stage1 evidence')
    prefix = state.get('imported_prefix')
    if prefix is not None:
        if imported is not None or accepted_prefix is not None:
            raise ValueError('nested prefix import is unsupported')
        from .dataset_prefix_import import prepare_prefix_import
        checked = prepare_prefix_import(settings.get('import_prefix'), settings.get('import_prefix_sha256'),
            settings, json.loads((root/'source_hashes.json').read_text()),
            json.loads((root/'input_hashes.json').read_text()))
        if checked != prefix or any(state['artifact_hashes'].get(n) != checked['stages'][n]['artifact_hashes'] for n in ('1','2')):
            raise ValueError('imported prefix evidence differs')
    elif settings.get('import_prefix') or settings.get('import_prefix_sha256'):
        raise ValueError('missing imported prefix evidence')
    expected = [(s, kind) for s in range(3 if prefix else 2 if imported else 1, end + 1) for kind in operations(s)]
    commands = state['commands']
    if accepted_prefix is not None:
        tail = commands[len(expected):]
        if ([(c['stage'], c['kind'], c.get('returncode')) for c in tail] !=
                [(3, 'teacher', 0), (3, 'prepare', 0), (3, 'context', 0), (3, 'train', 1)]):
            raise ValueError('unexpected failed stage-three history')
        commands = commands[:len(expected)]
    if ([(c['stage'], c['kind']) for c in commands] != expected
            or any(c.get('returncode') != 0 for c in commands)):
        raise ValueError('LDMR sequence lacks ordered successful native operations')
    verify_hashes(json.loads((root / 'source_hashes.json').read_text()), 'LDMR source')
    verify_hashes(json.loads((root / 'input_hashes.json').read_text()), 'LDMR input')
    previous = None
    protocol_id = None
    from .reviewing import review_boundaries
    steps = review_boundaries(settings['epochs'])
    for stage, domain in enumerate(DATASET_ORDER[:end], 1):
        hashes = state['artifact_hashes'][str(stage)]
        verify_hashes(hashes, 'LDMR accepted stage artifacts')
        output = root / f'stage_{stage}_{domain}'
        bank = root / f'bank_{stage}'
        acceptance = output / 'acceptance.json'
        if stage == 1 and imported is not None:
            output = Path(imported['stage_directory'])
            bank = Path(imported['bank_directory'])
            acceptance = Path(imported['acceptance'])
        evidence_root = root
        if prefix is not None and stage <= 2:
            descriptor = prefix['stages'][str(stage)]
            output = Path(descriptor['stage_directory'])
            bank = Path(descriptor['bank_directory'])
            acceptance = Path(descriptor['acceptance'])
            evidence_root = Path(prefix['original_run'])
        required = [acceptance] + [output / n for n in ('final_metrics.json',
            'resolved_stage.py', 'provenance.json', f'epoch_{settings["epochs"]}.pth',
            'dataset_ld/complete.json')]
        required += [bank / n for n in ('complete.json','bank.pkl','replay_seats.json','scores.json')]
        if stage > 1:
            required += [evidence_root / f'stage_{stage}_pseudo.json', output / 'loaded_initialization.json']
        if not all(str(p) in hashes for p in required):
            raise ValueError('LDMR stage seal omits required evidence')
        audit = json.loads(acceptance.read_text())
        receipt = json.loads((bank / 'complete.json').read_text())
        context = receipt.get('context', {})
        metrics = json.loads((output / 'final_metrics.json').read_text())
        protocol_id = protocol_id or metrics['protocol']['protocol_id']
        if (audit.get('status') != 'passed' or audit.get('stage') != stage or audit.get('steps') != steps
                or audit.get('checkpoint_sha256') != sha256(output / f'epoch_{settings["epochs"]}.pth')
                or audit.get('collection_complete_sha256') != sha256(output / 'dataset_ld/complete.json')
                or receipt.get('status') != 'complete' or receipt.get('stage') != stage
                or receipt.get('expected_steps') != steps or context.get('diagnostic') is not diagnostic
                or context.get('budget') != settings['budget'] or context.get('seed') != settings['seed']
                or receipt.get('collection_complete_sha256') != audit['collection_complete_sha256']
                or receipt.get('previous_complete_sha256') != previous
                or metrics != state['final_metrics'][str(stage)]
                or metrics.get('scope') != ('diagnostic' if diagnostic else 'full_training')
                or metrics['protocol'].get('diagnostic_scene_limit') != limit
                or metrics['protocol']['method'] != 'ldmr'
                or metrics['protocol']['stage'] != stage
                or metrics['protocol']['seen_datasets'] != list(DATASET_ORDER[:stage])
                or metrics['protocol']['protocol_id'] != protocol_id
                or context.get('protocol_id') != metrics['protocol']['protocol_id']):
            raise ValueError('LDMR accepted stage, bank chain or evaluation scope differs')
        verify_hashes({str(bank / n): h for n,h in receipt['artifacts'].items()}, 'LDMR bank artifacts')
        previous = sha256(bank / 'complete.json')
    return dict(status='passed' if accepted_prefix is None else 'prefix_passed', method='ldmr', completed_stages=list(range(1, end + 1)),
        diagnostic_scene_limit=settings['diagnostic_scene_limit'],
        scope='Six native detector stage audits, sealed online LD/reviews and original-bank chain; benchmark admission is separate',
        imported_stage1=imported, imported_prefix=prefix,
        status_sha256=sha256(root / 'status.json'),
        source_hashes_sha256=sha256(root / 'source_hashes.json'),
        input_hashes_sha256=sha256(root / 'input_hashes.json'),
        final_metrics=state['final_metrics'][str(end)])

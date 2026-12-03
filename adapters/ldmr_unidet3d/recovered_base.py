"""Explicit SUN base reuse after a failed post-training LD subprocess.

The original failed command remains failed. A recovered prefix adds separately
successful LD/bank commands and binds training, recovery and continuation sources.
This is not optimizer resume or a general source-change continuation escape hatch.
"""
from copy import deepcopy
import json
from pathlib import Path
from .sequence import sha256, verify_hashes, seal_stage, stage_operations


def require(condition, message):
    if not condition:
        raise ValueError(message)


def compatible_arguments(old, new, protocol, last_stage):
    require(protocol.stage_setting == 'sunrgbd40_s5_freqorder' and last_stage == 5,
            'recovered base supports full SUN S5 only')
    require(old.get('recipe') == new.get('recipe') == 'ldmr'
            and old.get('memory_mode') == new.get('memory_mode') == 'scene'
            and old.get('reviewing') is True and old.get('pseudo') is True,
            'recovered base requires the original scene LDMR recipe')
    excluded = {'work_dir', 'import_base', 'continue_from', 'recover_base', 'last_stage'}
    for key in (set(old) | set(new)) - excluded:
        require(str(old.get(key)) == str(new.get(key)), 'recovered setting changed: ' + key)
    require(not old.get('import_base') and not old.get('continue_from')
            and not old.get('recover_base'), 'chained recovery is unsupported')


def expected_commands(status, arguments, last):
    labels = [f's{stage}_{op}' for stage in range(1, last + 1)
              for op in stage_operations(stage, arguments['memory_mode'], arguments.get('pseudo', False))]
    if status.get('recovered_base'):
        labels.insert(labels.index('s1_bank'), 's1_ld_recovery')
    return labels


def validate_commands(status, arguments, last):
    if status.get('recovered_continuation'):
        from .recovered_continuation import verify_recovered_continuation
        verify_recovered_continuation(status['recovered_continuation'])
    commands = status.get('commands', [])
    require([c.get('label') for c in commands] == expected_commands(status, arguments, last),
            'sequence command inventory is incomplete or out of order')
    failed = [c for c in commands if c.get('returncode') != 0]
    if not status.get('recovered_base'):
        require(not failed, 'unsuccessful sequence commands')
        return
    provenance = status['recovered_base']
    path = Path(provenance['receipt'])
    require(sha256(path) == provenance['receipt_sha256'], 'recovery receipt changed')
    receipt = json.loads(path.read_text())
    require(receipt.get('schema') == 1 and receipt.get('status') == 'verified_posttraining_recovery',
            'invalid recovery receipt')
    verify_hashes(receipt['evidence_sha256'], 'recovery evidence')
    require(len(failed) == 1 and failed[0] == receipt['commands'][2]
            and failed[0]['label'] == 's1_training' and failed[0]['returncode'] == 1,
            'only the verified original post-training wrapper failure is recoverable')
    require(commands[:5] == receipt['commands'], 'recovered prefix commands changed')
    inherited = status.get('inherited_stages', {})
    require(inherited.get('1') == receipt['stage_directory']
            and all(key in {str(s) for s in range(1, last + 1)}
                    and Path(value).is_absolute() for key, value in inherited.items()),
            'recovered stage view mismatch')
    require(status.get('artifact_hashes', {}).get('1') == receipt['artifact_hashes'],
            'recovered stage artifacts differ from receipt')


def verify_recovered_base(status):
    if status.get('recovered_continuation'):
        from .recovered_continuation import verify_recovered_continuation
        verify_recovered_continuation(status['recovered_continuation'])
    provenance = status.get('recovered_base')
    if provenance is None:
        return
    require(sha256(provenance['receipt']) == provenance['receipt_sha256'], 'recovery receipt changed')
    receipt = json.loads(Path(provenance['receipt']).read_text())
    for key in ('evidence_sha256', 'training_sources', 'recovery_sources', 'artifact_hashes', 'inputs'):
        verify_hashes(receipt[key], 'recovered base ' + key)
    verify_hashes(provenance['branch_sources'], 'recovered branch sources')


def prepare_recovered_base(receipt_path, arguments, sources, inputs, protocol, last_stage):
    receipt_path = Path(receipt_path).resolve()
    receipt = json.loads(receipt_path.read_text())
    require(receipt.get('schema') == 1 and receipt.get('status') == 'verified_posttraining_recovery',
            'recovery is incomplete')
    old = json.loads(Path(receipt['original_arguments']).read_text())
    compatible_arguments(old, arguments, protocol, last_stage)
    require(inputs == receipt['inputs'], 'recovered input identity changed')
    # Explicitly list all source differences. Training/model/data/policy code
    # must remain identical; only the inference bug and recovery plumbing differ.
    original_root = Path(receipt['original_source'])
    current_root = Path(__file__).resolve().parents[2]
    allowed = {'adapters/tools/generate_pseudo.py', 'adapters/tools/run_sequence.py',
               'adapters/tools/audit_checkpoints.py', 'adapters/tools/audit_metrics.py',
               'adapters/ldmr_unidet3d/class_results.py',
               'adapters/ldmr_unidet3d/recovered_base.py'}
    differences = []
    for name, old_hash in receipt['training_sources'].items():
        path = Path(name)
        try: relative = str(path.relative_to(original_root))
        except ValueError:
            require(sources.get(name) == old_hash, 'external training source changed')
            continue
        replacement = current_root / relative
        require(str(replacement) in sources, 'missing continuation source: ' + relative)
        if sources[str(replacement)] != old_hash:
            require(relative in allowed, 'training source changed: ' + relative)
            differences.append(relative)
    original_relative = {str(Path(name).relative_to(original_root)) for name in receipt['training_sources'] if Path(name).is_relative_to(original_root)}
    for name in sources:
        path = Path(name)
        if path.is_relative_to(current_root):
            relative = str(path.relative_to(current_root))
            require(relative in original_relative or relative == 'adapters/ldmr_unidet3d/recovered_base.py', 'unexpected new continuation source: ' + relative)
    # Require the measured, fixed inference implementation, not an arbitrary edit.
    fixed = Path(receipt['recovery_source']) / 'adapters/tools/generate_pseudo.py'
    require(sources[str(current_root/'adapters/tools/generate_pseudo.py')] == sha256(fixed),
            'continuation inference differs from verified recovery')
    provenance = dict(receipt=str(receipt_path), receipt_sha256=sha256(receipt_path),
        original_run=receipt['original_run'], checkpoint_sha256=receipt['checkpoint_sha256'],
        branch_sources=sources, changed_existing_files=sorted(differences), optimizer_reused=False,
        interpretation='Original completed75-pass SUN base; failed post-training wrapper retained. '
                       'LD/bank recovered separately with explicit inference repair; fresh incremental optimizers.')
    state = dict(completed_stages=[1], commands=deepcopy(receipt['commands']),
        inherited_stages={'1': receipt['stage_directory']}, artifact_hashes={'1': receipt['artifact_hashes']},
        recovered_base=provenance)
    validate_commands(state, arguments, 1)
    verify_recovered_base(state)
    return state

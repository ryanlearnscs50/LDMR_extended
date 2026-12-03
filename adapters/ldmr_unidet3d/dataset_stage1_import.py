"""Import an audited recovered dataset stage one without rewriting its history."""
import hashlib
import json
from pathlib import Path
from .sequence import sha256, verify_hashes
from .dataset_context_recovery import verify_recovery

# These files implement metadata recovery or orchestration, not detector policy.
ALLOWED_CHANGES = {
    'adapters/ldmr_unidet3d/dataset_collection.py',
    'adapters/ldmr_unidet3d/dataset_ldmr_sequence.py',
    'adapters/ldmr_tr3d/dataset_bank_state.py',
    'adapters/ldmr_tr3d/dataset_ld_bank.py',
    'adapters/tools/audit_dataset_ldmr_stage.py',
    'adapters/tools/update_dataset_bank.py',
    'adapters/tools/run_dataset_ldmr_sequence.py',
}


def require(value, message):
    if not value:
        raise ValueError(message)


def source_compatibility(old_sources, original_root, sources, current_root):
    """Preserve all original detector/data/policy files; permit exact JSON fix."""
    original_root, current_root = Path(original_root), Path(current_root)
    differences = []
    for name, digest in old_sources.items():
        path = Path(name)
        if not path.is_relative_to(original_root):
            require(sources.get(name) == digest, 'external dataset source changed: ' + name)
            continue
        relative = str(path.relative_to(original_root))
        replacement = str(current_root / relative)
        require(replacement in sources, 'missing imported dataset source: ' + relative)
        if sources[replacement] == digest:
            continue
        if relative == 'adapters/ldmr_unidet3d/dataset_online.py':
            old = path.read_text()
            fixed = old.replace('from .collection import context_digest\n',
                'from .collection import context_digest\nfrom .dataset_collection import persisted_measurement_context\n', 1)
            fixed = fixed.replace("        self.context['training_config'] = runner.cfg.to_dict()\n",
                "        self.context['training_config'] = runner.cfg.to_dict()\n        self.context = persisted_measurement_context(self.context)\n", 1)
            require(fixed != old and hashlib.sha256(fixed.encode()).hexdigest() == sources[replacement],
                    'dataset online change exceeds persisted JSON normalization')
        else:
            require(relative in ALLOWED_CHANGES, 'dataset training source changed: ' + relative)
        differences.append(relative)
    return sorted(differences)


def seal_import(recovery_dir):
    """Build a manifest after real checkpoint audit and original-bank recovery."""
    recovery_dir = Path(recovery_dir).resolve()
    state = json.loads((recovery_dir/'status.json').read_text())
    require(state.get('status') == 'stage1_recovered_continuation_pending'
            and state.get('original_evidence_unchanged') is True,
            'dataset stage1 recovery is incomplete')
    require([(c['kind'], c.get('returncode')) for c in state['commands']] ==
            [('stage1_audit', 0), ('stage1_bank', 0)], 'unsuccessful stage1 recovery operations')
    verify_hashes(json.loads((recovery_dir/'source_manifest.json').read_text()), 'stage1 recovery source')
    proof = json.loads((recovery_dir/'context_recovery.json').read_text())
    stage_dir = Path(proof['collection']).parent
    original = stage_dir.parent
    evidence = json.loads((recovery_dir/'original_evidence_sha256.json').read_text())
    verify_hashes(evidence, 'original recovered dataset evidence')
    for path in recovery_dir.rglob('*'):
        if path.is_file() and (path.is_relative_to(recovery_dir/'bank_1') or path.name in
                ('status.json', 'stage1_acceptance.json', 'context_recovery.json',
                 'original_evidence_sha256.json', 'source_manifest.json', 'source_changes.json',
                 'launch.json', 'run_recovery.py', 'stage1_audit.log', 'stage1_bank.log')):
            evidence[str(path)] = sha256(path)
    return dict(schema=1, kind='audited_recovered_dataset_stage1', original_run=str(original),
                stage_directory=str(stage_dir), bank_directory=str(recovery_dir/'bank_1'),
                acceptance=str(recovery_dir/'stage1_acceptance.json'),
                recovery_directory=str(recovery_dir), evidence_sha256=evidence)


def prepare_stage1_import(receipt_path, receipt_sha256, settings, sources, inputs):
    require(bool(receipt_path) and bool(receipt_sha256), 'stage1 import requires a pinned receipt')
    receipt_path = Path(receipt_path).resolve()
    verify_hashes({str(receipt_path): receipt_sha256}, 'dataset stage1 import receipt')
    receipt = json.loads(receipt_path.read_text())
    require(receipt.get('schema') == 1 and receipt.get('kind') == 'audited_recovered_dataset_stage1',
            'unsupported stage1 import receipt')
    verify_hashes(receipt['evidence_sha256'], 'recovered dataset stage1')
    # Reconstruct the receipt from the recovery supervisor's evidence, not claims
    # supplied by an otherwise internally consistent caller manifest.
    require(receipt == seal_import(receipt['recovery_directory']), 'stage1 import manifest differs from recovery')
    original = Path(receipt['original_run'])
    old = json.loads((original/'arguments.json').read_text())
    state = json.loads((original/'status.json').read_text())
    require(state.get('status') == 'failed' and [(c['stage'], c['kind'], c.get('returncode'))
        for c in state['commands']] == [(1,'prepare',0),(1,'context',0),(1,'train',0),(1,'audit',1)],
        'original failed audit history changed')
    require(settings.get('backend', 'unidet3d') == 'unidet3d'
            and old.get('diagnostic_scene_limit') is None and settings.get('diagnostic_scene_limit') is None,
            'stage1 import supports full UniDet3D only')
    for key in ('epochs','validation_interval','batch_size','workers','budget','seed',
                'host_python','legacy_python','upstream_root','roots_json','exports_json'):
        require(str(old.get(key)) == str(settings.get(key)), 'imported dataset setting changed: ' + key)
    require(inputs == json.loads((original/'input_hashes.json').read_text()), 'imported native inputs differ')
    verify_hashes(inputs, 'imported native inputs')
    old_sources = json.loads((original/'source_hashes.json').read_text())
    verify_hashes(old_sources, 'original dataset source')
    verify_hashes(sources, 'continuation dataset source')
    differences = source_compatibility(old_sources, Path(old['tools']).parents[1],
                                      sources, Path(settings['tools']).parents[1])
    stage = Path(receipt['stage_directory']);bank = Path(receipt['bank_directory'])
    audit = json.loads(Path(receipt['acceptance']).read_text())
    complete = json.loads((stage/'dataset_ld/complete.json').read_text())
    bank_receipt = json.loads((bank/'complete.json').read_text())
    from .reviewing import review_boundaries
    steps = review_boundaries(settings['epochs'])
    require(audit.get('status') == 'passed' and audit.get('stage') == 1 and audit.get('steps') == steps
            and audit.get('diagnostic_scene_limit') is None
            and audit.get('checkpoint_sha256') == sha256(stage/f'epoch_{settings["epochs"]}.pth')
            and audit.get('collection_complete_sha256') == sha256(stage/'dataset_ld/complete.json'),
            'imported stage1 audit differs')
    proof = audit['context_recovery']
    require(verify_recovery(stage/'dataset_ld', audit['collection_complete_sha256'],
                           proof['receipt'], proof['receipt_sha256']) == proof,
            'stage1 recovery proof differs')
    require(bank_receipt.get('status') == 'complete' and bank_receipt.get('stage') == 1
            and bank_receipt.get('previous_complete_sha256') is None
            and bank_receipt.get('collection_complete_sha256') == audit['collection_complete_sha256']
            and bank_receipt.get('context_recovery') == proof
            and bank_receipt.get('expected_steps') == steps
            and bank_receipt['context'].get('budget') == settings['budget']
            and bank_receipt['context'].get('seed') == settings['seed']
            and bank_receipt['context'].get('diagnostic') is False,
            'recovered bank differs from imported recipe')
    verify_hashes({str(bank/n): v for n,v in bank_receipt['artifacts'].items()}, 'imported bank artifacts')
    verify_hashes({str(receipt_path): receipt_sha256}, 'dataset stage1 import receipt')
    return dict(receipt=str(receipt_path), receipt_sha256=receipt_sha256,
                stage_directory=str(stage), bank_directory=str(bank), acceptance=receipt['acceptance'],
                artifact_hashes=receipt['evidence_sha256'], changed_sources=differences,
                original_failed_audit_retained=True, optimizer_reused=False)

"""Explicit two-stage import after the S3DIS replay pipeline failure.

The original failed run and its recovered first-stage provenance stay immutable.
The receipt pins both the reviewed pipeline repair and continuation source.
"""
import json
from pathlib import Path
from .sequence import sha256, verify_hashes
from .dataset_stage1_import import require

REPAIR_FILES = {'adapters/ldmr_unidet3d/dataset_replay_host.py',
                'adapters/ldmr_unidet3d/dataset_transforms.py'}
ORCHESTRATION_FILES = {'adapters/ldmr_unidet3d/dataset_prefix_import.py',
                       'adapters/ldmr_unidet3d/dataset_ldmr_sequence.py',
                       'adapters/tools/run_dataset_ldmr_sequence.py'}


def prepare_prefix_import(path, digest, settings, sources, inputs):
    require(path and digest, 'prefix import requires pinned receipt')
    path = Path(path).resolve()
    verify_hashes({str(path): digest}, 'prefix receipt')
    receipt = json.loads(path.read_text())
    require(receipt.get('kind') == 's3dis_repaired_dataset_prefix_v1', 'unsupported prefix receipt')
    original = Path(receipt['original_run'])
    verify_hashes(receipt['evidence_sha256'], 'prefix evidence')
    old = json.loads((original/'arguments.json').read_text())
    state = json.loads((original/'status.json').read_text())
    require(settings.get('backend', 'unidet3d') == old.get('backend', 'unidet3d') == 'unidet3d'
            and settings.get('diagnostic_scene_limit') is None and old.get('diagnostic_scene_limit') is None,
            'prefix requires full UniDet3D run')
    for key in ('epochs', 'validation_interval', 'batch_size', 'workers', 'budget', 'seed',
                'host_python', 'legacy_python', 'upstream_root', 'roots_json', 'exports_json'):
        require(str(old.get(key)) == str(settings.get(key)), 'prefix setting changed: ' + key)
    require(inputs == json.loads((original/'input_hashes.json').read_text()), 'prefix inputs differ')
    verify_hashes(inputs, 'prefix native inputs')
    verify_hashes(sources, 'prefix continuation source')
    old_sources = json.loads((original/'source_hashes.json').read_text())
    old_root, new_root = Path(old['tools']).parents[1], Path(settings['tools']).parents[1]
    changes = {}
    expected_paths = set()
    for name, value in old_sources.items():
        p = Path(name)
        replacement = str(new_root/p.relative_to(old_root)) if p.is_relative_to(old_root) else name
        expected_paths.add(replacement)
        require(replacement in sources, 'missing prefix source: ' + replacement)
        if sources[replacement] != value:
            require(p.is_relative_to(old_root), 'external prefix source changed')
            rel = str(p.relative_to(old_root))
            require(rel in REPAIR_FILES | ORCHESTRATION_FILES, 'unapproved prefix source: ' + rel)
            changes[rel] = sources[replacement]
    for name in set(sources) - expected_paths:
        p = Path(name)
        require(p.is_relative_to(new_root) and str(p.relative_to(new_root)) in ORCHESTRATION_FILES,
                'unapproved additional prefix source')
        changes[str(p.relative_to(new_root))] = sources[name]
    require(changes == receipt['changed_sources'], 'prefix source changes differ from pinned receipt')
    review = json.loads(Path(receipt['repair_review']).read_text())
    require(review.get('status') == 'cpu_preflight_passed' and review.get('tests') is True,
            'pipeline repair preflight missing')
    require(set(review['changed_file_hashes']) == REPAIR_FILES and
            all(changes.get(k) == v for k, v in review['changed_file_hashes'].items()),
            'pipeline repair differs from tested source')
    required = [original/n for n in ('arguments.json','status.json','input_hashes.json','source_hashes.json')]
    required.append(Path(receipt['repair_review']))
    require(all(str(p) in receipt['evidence_sha256'] for p in required), 'prefix receipt omits history')
    from .dataset_ldmr_sequence import audit_sequence
    report = audit_sequence(original, accepted_prefix=2)
    require(report == receipt['prefix_audit'], 'prefix audit differs')
    stages = {'1': state['imported_stage1']}
    stages['2'] = dict(stage_directory=str(original/'stage_2_arkitscenes'),
                       bank_directory=str(original/'bank_2'),
                       acceptance=str(original/'stage_2_arkitscenes/acceptance.json'),
                       artifact_hashes=state['artifact_hashes']['2'])
    require(all(Path(d['stage_directory']).is_dir() for d in stages.values()), 'missing prefix stage')
    return dict(receipt=str(path), receipt_sha256=digest, stages=stages,
                original_run=str(original), changed_sources=changes, optimizer_reused=False)

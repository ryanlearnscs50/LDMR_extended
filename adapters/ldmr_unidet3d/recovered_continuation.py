"""Explicit source migration for a stopped SUN recovered-base continuation.

Only continuation plumbing may differ. Detector, teacher, data and policy sources
must be byte-identical. Original source paths and failed commands remain intact.
"""
import json
from pathlib import Path

from .sequence import continuation, sha256, verify_hashes
from .recovered_base import require

ALLOWED_CHANGES = frozenset({
    'adapters/ldmr_unidet3d/sequence.py',
    'adapters/ldmr_unidet3d/recovered_base.py',
    'adapters/tools/run_sequence.py',
})
ADDED_MODULE = 'adapters/ldmr_unidet3d/recovered_continuation.py'


def source_transition(old, new, old_root, new_root):
    """Verify a complete one-to-one source map, with one new validator module."""
    old_root, new_root = Path(old_root), Path(new_root)
    require(old_root.is_absolute() and new_root.is_absolute(), 'source roots must be absolute')
    verify_hashes(old, 'original continuation sources')
    verify_hashes(new, 'new continuation sources')
    expected, changed = set(), []
    for name, digest in old.items():
        path = Path(name)
        try:
            relative = str(path.relative_to(old_root))
        except ValueError:
            require(new.get(name) == digest, 'external source changed: ' + name)
            expected.add(name)
            continue
        replacement = str(new_root / relative)
        expected.add(replacement)
        require(replacement in new, 'missing mapped source: ' + relative)
        if new[replacement] != digest:
            require(relative in ALLOWED_CHANGES, 'non-plumbing source changed: ' + relative)
            changed.append(relative)
    expected.add(str(new_root / ADDED_MODULE))
    require(set(new) == expected, 'unexpected added or missing source')
    return sorted(changed)


def verify_recovered_continuation(provenance):
    path = Path(provenance['receipt'])
    require(sha256(path) == provenance['receipt_sha256'], 'continuation receipt changed')
    receipt = json.loads(path.read_text())
    require(receipt.get('schema') == 1 and receipt.get('kind') == 'sun_recovered_prefix',
            'invalid recovered continuation receipt')
    original = Path(receipt['previous_run'])
    require(original.is_absolute(), 'previous run must be absolute')
    expected = {str(original / (name + '.json')) for name in
                ('arguments', 'status', 'source_hashes', 'input_hashes')}
    require(set(receipt['evidence']) == expected, 'incomplete predecessor evidence')
    verify_hashes(receipt['evidence'], 'continuation predecessor')
    old = json.loads((original / 'source_hashes.json').read_text())
    require(old == receipt['old_sources'], 'original source map mismatch')
    require(str(Path(receipt['old_source_root']) / 'adapters/tools/run_sequence.py') in old,
            'old source root does not identify recorded sequence implementation')
    source_transition(old, receipt['new_sources'], receipt['old_source_root'],
                      receipt['new_source_root'])
    return receipt


def prepare_recovered_continuation(path, digest, arguments, sources, inputs, protocol, last_stage):
    provenance = dict(receipt=str(Path(path).absolute()), receipt_sha256=digest)
    receipt = verify_recovered_continuation(provenance)
    require(protocol.stage_setting == 'sunrgbd40_s5_freqorder' and last_stage == 5,
            'recovered continuation supports full SUN S5 only')
    require(arguments.get('recipe') == 'ldmr' and arguments.get('memory_mode') == 'scene',
            'recovered continuation requires scene LDMR')
    require(Path(receipt['new_source_root']) == Path(__file__).resolve().parents[2],
            'receipt does not bind executing source root')
    require(sources == receipt['new_sources'], 'new source map mismatch')
    previous = Path(receipt['previous_run'])
    status = json.loads((previous / 'status.json').read_text())
    require(bool(status.get('recovered_base')) and not status.get('recovered_continuation'),
            'expected original recovered-base branch, not a chained source migration')
    result = continuation(previous, arguments, receipt['old_sources'], inputs, protocol, last_stage)
    result['recovered_continuation'] = provenance
    return result

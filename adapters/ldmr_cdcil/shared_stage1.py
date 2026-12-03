"""Explicit matched stage-1 reuse, without inventing an LDMR trajectory.

A sealed bundle snapshots donor provenance while its later stages may continue.
Cross-method consumers get identical tensors with explicit inherited-base metadata;
the original checkpoint is never modified. LDMR consumers additionally require
an original LDMR donor, complete observations and its sealed stage-1 bank.
"""
import argparse
from copy import deepcopy
import json
from pathlib import Path

from .contract import PROTOCOL_ID, stage_spec
from .preflight import sha256
from ldmr_unidet3d.sequence import verify_hashes

METHODS = ('fine_tuning', 'pseudo', 'ldmr', 'tr3d_obj')
# These files orchestrate stages; all detector/data/optimizer implementations
# remain in the comparison. A new orchestration version cannot waive that check.
ORCHESTRATION = {'adapters/ldmr_cdcil/shared_stage1.py',
                 'adapters/ldmr_cdcil/sequence.py',
                 'adapters/ldmr_cdcil/tr3d_sequence.py'}


def _json(path):
    return json.loads(Path(path).read_text())


def _source_root(receipt, detector):
    if detector == 'tr3d':
        return Path(receipt['base']).resolve().parents[2]
    candidates = [Path(p).resolve().parents[2] for p in receipt.get('method_source', {})
                  if p.endswith('/adapters/ldmr_cdcil/configuration.py')]
    if not candidates:
        # Modern FT source hashes are relative to ldmr_cdcil. The receipt must
        # explicitly retain its root when it is prepared by the shared driver.
        if receipt.get('source_root'):
            return Path(receipt['source_root']).resolve()
        raise ValueError('donor lacks a verifiable source root')
    return candidates[0]


def _hashes(receipt, detector):
    if detector == 'tr3d':
        return dict(receipt['inputs'])
    hashes = {}
    for field in ('configs', 'annotations', 'upstream_source', 'method_source', 'training_source',
                  'ldmr_inputs', 'ldmr_sources', 'object_inputs'):
        hashes.update(receipt.get(field, {}))
    root = _source_root(receipt, detector)
    hashes.update({str(root/'adapters/ldmr_cdcil'/p): h
                   for p, h in receipt['source'].items()})
    for field in ('backbone', 'root_manifest'):
        if receipt.get(field+'_sha256'):
            hashes[receipt[field]] = receipt[field+'_sha256']
    return hashes


def _recipe(receipt, detector):
    if detector == 'tr3d':
        from mmcv import Config
        path = receipt['configs'][0]
    else:
        from .configuration import activate
        activate(receipt['upstream'])
        from mmengine import Config
        path = str(Path(receipt['root_manifest']).parent/'stage1.py')
    cfg = Config.fromfile(path).to_dict()
    # Work paths and bookkeeping do not influence the common stage1 training.
    # Everything else, including worker count, seed, sampler and hooks, is exact.
    for key in ('work_dir', 'cdcil'):
        cfg.pop(key, None)
    if cfg.get('load_from'):
        cfg['load_from'] = {'sha256': sha256(cfg['load_from'])}
    # Configs consist of Python literals; round-trip normalizes tuples only.
    return json.loads(json.dumps(cfg, sort_keys=True))


def _source_fingerprint(receipt, detector):
    root = _source_root(receipt, detector)
    upstream = Path(receipt['upstream']).resolve()
    result = {}
    for path, digest in _hashes(receipt, detector).items():
        p = Path(path).resolve()
        try:
            relative = str(p.relative_to(root))
        except ValueError:
            try:
                relative = str(p.relative_to(upstream))
            except ValueError:
                continue
            if relative.endswith('.py'):
                result['upstream/'+relative] = digest
            continue
        if (relative.startswith(('adapters/', 'mmdet3d/', 'configs/', 'tools/'))
                and relative.endswith('.py') and relative not in ORCHESTRATION):
            result[relative] = digest
    if not result:
        raise ValueError('stage1 source fingerprint is empty')
    return result


def _validate_checkpoint(checkpoint, detector, method):
    if method not in METHODS:
        raise ValueError('unsupported shared-base method')
    if detector == 'tr3d':
        from .tr3d_pseudo import validate_teacher
        validate_teacher(checkpoint, 1, method)
    elif detector == 'unidet3d':
        from .methods import validate_completed
        validate_completed(checkpoint['meta'], 1, method)
        state = checkpoint['state_dict']
        if (state['decoder.outs_cls.2.weight'].shape[0] != stage_spec(1)['head_rows']
                or state['decoder.outs_cls.2.bias'].shape[0] != stage_spec(1)['head_rows']):
            raise ValueError('shared-base head differs')
    else:
        raise ValueError('unsupported detector')


def _verify_ld(bundle):
    from .ld_collection import load
    from .bank import replay_seats
    from .ldmr_sequence import verify_final_observation, verify_bank_boundary
    if bundle['method'] != 'ldmr' or not bundle.get('bank') or not bundle.get('context'):
        raise ValueError('LDMR sharing requires donor stage1 observations and bank')
    bank = bundle['bank']
    collection = bundle['collection']
    load(collection, 1, bundle['collection_sha256'], detector=bundle['detector'])
    boundary = verify_final_observation(collection, 1, bundle['stage'], detector=bundle['detector'])
    if bank.get('final_observation') != boundary:
        raise ValueError('donor bank final observation differs')
    replay_seats(bank['path'], 1, bank['sha256'], detector=bundle['detector'])
    verify_bank_boundary(bank, [bundle['stage']])
    verify_hashes({bundle['context']['path']: bundle['context']['sha256']}, 'shared LD context')
    if _json(Path(collection)/'context.json').get('online_plan_sha256') != bundle['context']['sha256']:
        raise ValueError('donor observation history uses a different LD plan')
    if _json(bundle['context']['path'])['seed'] != bundle['seed']:
        raise ValueError('donor LD seed differs')


def publish(receipt_path, detector, output):
    """Publish once after stage1 (and its bank for LDMR), not after stage6."""
    import torch
    receipt_path = Path(receipt_path).resolve()
    receipt = _json(receipt_path)
    if receipt.get('method') not in METHODS or receipt.get('status') in ('failed', 'diagnostic_complete'):
        raise ValueError('donor is failed, diagnostic or has an unsupported method')
    if receipt.get('stage1_donor') or receipt.get('shared_stage1'):
        raise ValueError('publish the original training receipt, not a repaired/inherited sequence')
    stages = [s for s in receipt.get('stages', []) if s.get('stage') == 1]
    completion = receipt_path.parent/'stage1/completion.json'
    if not stages and detector == 'tr3d' and completion.is_file():
        stages = [_json(completion)]
    if len(stages) != 1 or stages[0].get('analysis_only'):
        raise ValueError('donor needs one completed production stage1')
    stage = stages[0]
    inputs = _hashes(receipt, detector)
    if detector == 'tr3d':
        if not completion.is_file() or _json(completion) != stage:
            raise ValueError('donor stage1 differs from training completion receipt')
        inputs[str(completion)] = sha256(completion)
    inputs[stage['checkpoint']] = stage['sha256']
    verify_hashes(inputs, 'shared-base donor')
    checkpoint = torch.load(stage['checkpoint'], map_location='cpu')
    _validate_checkpoint(checkpoint, detector, receipt['method'])
    if detector == 'tr3d':
        trained_inputs = checkpoint['meta'].get('prepared_inputs', {})
        if any(trained_inputs.get(p) != h for p, h in receipt['inputs'].items()):
            raise ValueError('donor checkpoint was trained from different prepared inputs')
    if checkpoint['meta'].get('shared_stage1'):
        raise ValueError('publish the original donor, not an inherited checkpoint')
    bundle = dict(version=1, protocol_id=PROTOCOL_ID, detector=detector,
                  method=receipt['method'], seed=receipt['seed'], stage=stage,
                  recipe=_recipe(receipt, detector), source=_source_fingerprint(receipt, detector),
                  inputs=inputs, original_receipt=str(receipt_path))
    if receipt['method'] == 'ldmr':
        banks = [b for b in receipt.get('banks', []) if b.get('stage') == 1]
        contexts = receipt.get('ld_contexts', [])
        if len(banks) != 1 or not contexts:
            raise ValueError('LDMR stage1 bank/observations are not yet complete')
        bundle.update(bank=banks[0], context=contexts[0],
                      collection=str(Path(stage['checkpoint']).parent/'aligned_ld'))
        bundle['collection_sha256'] = sha256(Path(bundle['collection'])/'complete.json')
        _verify_ld(bundle)
    out = Path(output).resolve()
    out.mkdir(parents=True, exist_ok=False)
    # Snapshot the mutable campaign receipt, so later stages cannot invalidate it.
    snapshot = out/'donor_receipt.json'
    snapshot.write_text(json.dumps(receipt, indent=2)+'\n')
    bundle['inputs'][str(snapshot)] = sha256(snapshot)
    path = out/'bundle.json'
    path.write_text(json.dumps(bundle, indent=2)+'\n')
    return dict(path=str(path), sha256=sha256(path))


def attach(receipt_path, bundle_path):
    """Bind a fresh recipient to a donor; no training or donor mutation."""
    receipt_path = Path(receipt_path).resolve()
    receipt = _json(receipt_path)
    if (receipt.get('status') not in ('prepared', 'prepared_not_trained')
            or receipt.get('stages') or receipt.get('stage1_donor') or receipt.get('shared_stage1')):
        raise ValueError('shared stage1 can only bind a fresh recipient without another donor')
    bundle = _json(bundle_path)
    _compatible(bundle, receipt)
    receipt['shared_stage1'] = dict(path=str(Path(bundle_path).resolve()), sha256=sha256(bundle_path))
    receipt_path.write_text(json.dumps(receipt, indent=2)+'\n')
    return receipt['shared_stage1']


def _compatible(bundle, receipt):
    if bundle.get('version') != 1 or bundle.get('protocol_id') != PROTOCOL_ID:
        raise ValueError('historical shared-base protocol is not accepted')
    detector = 'tr3d' if isinstance(receipt['configs'], list) else 'unidet3d'
    if bundle['detector'] != detector or receipt['method'] not in METHODS or bundle['seed'] != receipt['seed']:
        raise ValueError('shared-base detector, method or seed differs')
    verify_hashes(bundle['inputs'], 'shared-base immutable donor')
    verify_hashes(_hashes(receipt, detector), 'shared-base recipient')
    if bundle['recipe'] != _recipe(receipt, detector):
        raise ValueError('stage1 training recipe differs')
    if bundle['source'] != _source_fingerprint(receipt, detector):
        raise ValueError('stage1 implementation differs; explicit compatibility audit required')
    if receipt['method'] == 'ldmr':
        _verify_ld(bundle)
    return detector


def adopt(receipt, output):
    """Consume a pinned donor before launching stage2; returns stage1 receipt."""
    import torch
    descriptor = receipt['shared_stage1']
    verify_hashes({descriptor['path']: descriptor['sha256']}, 'shared-base bundle')
    bundle = _json(descriptor['path'])
    detector = _compatible(bundle, receipt)
    original = bundle['stage']
    checkpoint = torch.load(original['checkpoint'], map_location='cpu')
    _validate_checkpoint(checkpoint, detector, bundle['method'])
    output = Path(output).resolve()
    output.mkdir(exist_ok=False)
    provenance = dict(**descriptor, donor_checkpoint=original['checkpoint'],
                      donor_sha256=original['sha256'], donor_method=bundle['method'],
                      recipient_method=receipt['method'], optimizer_reused=False)
    if receipt['method'] == bundle['method']:
        # In particular, preserve the hash that seals an LDMR bank's boundary.
        stage = deepcopy(original)
    else:
        if receipt['method'] == 'ldmr':
            raise ValueError('a non-LDMR donor cannot create LDMR evidence')
        from .methods import method_id
        if detector == 'tr3d':
            from .tr3d_pseudo import method_id
        # The optimizer is fresh at stage2. Preserve state_dict sparse metadata.
        derived = dict(state_dict=checkpoint['state_dict'], meta=deepcopy(checkpoint['meta']))
        derived['meta'].update(cdcil_method=receipt['method'],
                               cdcil_method_id=method_id(receipt['method']), shared_stage1=provenance)
        for key in ('cdcil_replay_seats', 'cdcil_exposure'):
            derived['meta'].pop(key, None)
        path = output/'inherited.pth'
        torch.save(derived, path)
        restored = torch.load(path, map_location='cpu')
        _validate_checkpoint(restored, detector, receipt['method'])
        if (set(restored['state_dict']) != set(checkpoint['state_dict']) or
                any(not torch.equal(v, restored['state_dict'][k]) for k, v in checkpoint['state_dict'].items()) or
                getattr(restored['state_dict'], '_metadata', None) != getattr(checkpoint['state_dict'], '_metadata', None)):
            raise ValueError('inherited stage1 tensors or sparse metadata changed')
        stage = dict(stage=1, checkpoint=str(path), sha256=sha256(path),
                     method=receipt['method'], status='complete', analysis_only=False,
                     epoch=stage_spec(1)['epochs'], iter=stage_spec(1)['optimizer_steps'])
    stage['shared_stage1'] = provenance
    if receipt['method'] == 'ldmr':
        receipt['banks'] = [deepcopy(bundle['bank'])]
        receipt['ld_contexts'] = [deepcopy(bundle['context'])]
    (output/'reuse.json').write_text(json.dumps(dict(stage=stage, provenance=provenance), indent=2)+'\n')
    verify_hashes(bundle['inputs'], 'shared-base donor after adoption')
    return stage


def main():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest='command', required=True)
    pub = commands.add_parser('publish')
    pub.add_argument('--receipt', required=True)
    pub.add_argument('--detector', choices=['tr3d', 'unidet3d'], required=True)
    pub.add_argument('--output', required=True)
    bind = commands.add_parser('attach')
    bind.add_argument('--receipt', required=True)
    bind.add_argument('--bundle', required=True)
    a = p.parse_args()
    result = publish(a.receipt, a.detector, a.output) if a.command == 'publish' else attach(a.receipt, a.bundle)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()

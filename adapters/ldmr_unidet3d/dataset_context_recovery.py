"""Explicit read-only recovery of the historical stage-one JSON key digest.

Only two native validation label maps are reconstructed. The resulting digest
must equal the original recorded digest; no artifacts or measurements change.
Callers must supply a separately pinned receipt. Normal loading stays strict.
"""
from copy import deepcopy
import json
from pathlib import Path
from .collection import context_digest
from .sequence import sha256, verify_hashes

RULE = 'stage1-native-val-label-map-integer-keys-v1'
MAPS = ('label_mapping', 'label2cat')


def reconstructed_digest(context):
    if context.get('stage') != 1 or context.get('diagnostic_scene_limit') is not None:
        raise ValueError('legacy context recovery only supports full stage one')
    restored = deepcopy(context)
    try:
        meta = restored['training_config']['val_dataloader']['dataset']['datasets'][0]['metainfo']
        for name in MAPS:
            mapping = meta[name]
            if (not isinstance(mapping, dict) or not mapping
                    or any(not isinstance(k, str) or not k.isdecimal()
                           or str(int(k)) != k for k in mapping)):
                raise ValueError('legacy label map keys are not canonical integer strings')
            meta[name] = {int(k): v for k, v in mapping.items()}
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError('unsupported legacy validation label-map structure') from exc
    if json.loads(json.dumps(restored, allow_nan=False)) != context:
        raise ValueError('legacy reconstruction changed persisted values')
    digest = context_digest(restored)
    if digest == context_digest(context):
        raise ValueError('context does not need legacy integer-key recovery')
    return digest


def recovery_payload(directory, expected_complete_sha256):
    directory = Path(directory).resolve()
    verify_hashes({str(directory/'complete.json'): expected_complete_sha256}, 'legacy collection receipt')
    complete = json.loads((directory/'complete.json').read_text())
    verify_hashes({str(directory/'context.json'): complete['artifacts']['context.json']}, 'legacy context')
    context = json.loads((directory/'context.json').read_text())
    digest = reconstructed_digest(context)
    if complete.get('status') != 'complete' or digest != complete.get('measurement_sha256'):
        raise ValueError('reconstructed context does not match original measurement digest')
    return dict(schema=1, rule=RULE, collection=str(directory),
                complete_sha256=expected_complete_sha256,
                context_sha256=sha256(directory/'context.json'),
                persisted_digest=context_digest(context), original_measurement_sha256=digest,
                interpretation='Read-only integer-key reconstruction; original training, snapshots, scores and failure remain unchanged. Full collection and checkpoint audit required separately.')


def verify_recovery(directory, expected_complete_sha256, receipt, receipt_sha256):
    if not receipt or not receipt_sha256:
        raise ValueError('legacy context recovery requires a pinned receipt and SHA256')
    receipt = Path(receipt).resolve()
    verify_hashes({str(receipt): receipt_sha256}, 'legacy recovery receipt')
    payload = json.loads(receipt.read_text())
    if payload != recovery_payload(directory, expected_complete_sha256):
        raise ValueError('legacy context recovery receipt differs from original evidence')
    return dict(receipt=str(receipt), receipt_sha256=receipt_sha256,
                rule=RULE, original_measurement_sha256=payload['original_measurement_sha256'])

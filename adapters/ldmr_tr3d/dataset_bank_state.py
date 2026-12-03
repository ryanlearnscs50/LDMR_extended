"""Sealed dataset scene-bank transitions using the original legacy bank.

Run in the TR3D runtime, after native online collection completes. Every stage
has its own immutable directory; prior bank state is loaded with exact policy,
protocol, stage and hash checks before a new state is published.
"""
import json
import os
from pathlib import Path
import tempfile

from .dataset_ld_bank import make_dataset_bank, update_dataset_bank_from_collection
from ldmr_unidet3d.sequence import sha256, verify_hashes
from mmdet3d.datasets.scene_memory_bank import SceneMemoryBank


def bank_context(protocol, scene_counts, budget, seed, diagnostic):
    return dict(version=1, protocol_id=protocol.identity,
        dataset_classes={d: list(v) for d,v in protocol.classes.items()},
        scene_counts={str(k): v for k,v in scene_counts.items()}, budget=budget,
        seed=seed, diagnostic=diagnostic)


def load_dataset_bank(directory, protocol, stage, *, scene_counts, budget, seed,
                      expected_complete_sha256, diagnostic=False):
    directory = Path(directory).resolve()
    verify_hashes({str(directory/'complete.json'): expected_complete_sha256}, 'dataset bank receipt')
    receipt = json.loads((directory/'complete.json').read_text())
    if receipt.get('context_recovery'):
        from ldmr_unidet3d.dataset_context_recovery import verify_recovery
        proof = receipt['context_recovery']
        verify_hashes({proof['receipt']: proof['receipt_sha256']}, 'bank recovery receipt')
        payload = json.loads(Path(proof['receipt']).read_text())
        if verify_recovery(payload['collection'], receipt['collection_complete_sha256'],
                           proof['receipt'], proof['receipt_sha256']) != proof:
            raise ValueError('dataset bank recovery provenance differs')
    context = bank_context(protocol, scene_counts, budget, seed, diagnostic)
    if (receipt.get('status') != 'complete' or receipt.get('stage') != stage
            or receipt.get('context') != context
            or set(receipt.get('artifacts', {})) != {'bank.pkl', 'replay_seats.json', 'scores.json'}):
        raise ValueError('dataset bank stage, policy or protocol differs from requested state')
    verify_hashes({str(directory/n): h for n,h in receipt['artifacts'].items()}, 'dataset bank artifacts')
    fresh = make_dataset_bank(protocol, scene_counts, budget=budget, seed=seed)
    bank = SceneMemoryBank.load_checkpoint(str(directory/'bank.pkl'), expected_stage=stage,
        expected_config=fresh._checkpoint_config, expected_context=context)
    actual = [dict(scene_id=e['scene_id'], save_stage=e['save_stage']) for e in bank.list_memory_entries()]
    if json.loads((directory/'replay_seats.json').read_text()) != actual:
        raise ValueError('dataset replay seats differ from restored original bank')
    for entry in bank.list_memory_entries():
        row = entry['snapshot']['data_info']
        domain = protocol.current_dataset(entry['save_stage'])
        if (row['dataset'] != domain or row['sample_idx'] != entry['scene_id']
                or not set(map(int,row['annos']['class'])).issubset(protocol.local_to_global[domain])):
            raise ValueError('dataset bank annotations differ from saved native visibility')
    verify_hashes({str(directory/'complete.json'): expected_complete_sha256}, 'dataset bank receipt')
    return bank


def advance_dataset_bank(records, protocol, stage, collection, output, *, expected_steps,
                         collection_sha256, scene_counts, budget=120, seed=200,
                         previous=None, previous_sha256=None, diagnostic=False,
                         context_recovery=None, context_recovery_sha256=None):
    protocol.current_dataset(stage)
    if type(budget) is not int or budget < 1 or type(seed) is not int:
        raise ValueError('dataset bank budget/seed must be valid integers')
    if (stage > 1) != bool(previous) or bool(previous) != bool(previous_sha256):
        raise ValueError('later dataset bank stages require a pinned preceding bank')
    output = Path(output).resolve()
    if output.exists():
        raise ValueError('dataset bank output exists; refusing to overwrite')
    bank = (load_dataset_bank(previous, protocol, stage-1, scene_counts=scene_counts,
        budget=budget, seed=seed, expected_complete_sha256=previous_sha256,
        diagnostic=diagnostic) if previous else make_dataset_bank(protocol, scene_counts,
        budget=budget, seed=seed))
    scores = update_dataset_bank_from_collection(bank, records, protocol, stage, collection,
        expected_steps=expected_steps, expected_complete_sha256=collection_sha256,
        allow_diagnostic=diagnostic, context_recovery=context_recovery,
        context_recovery_sha256=context_recovery_sha256)
    context = bank_context(protocol, scene_counts, budget, seed, diagnostic)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix='.dataset_bank_') as temporary:
        temporary = Path(temporary)
        bank.save_checkpoint(str(temporary/'bank.pkl'), stage, context=context)
        seats = [dict(scene_id=e['scene_id'],save_stage=e['save_stage']) for e in bank.list_memory_entries()]
        for name,payload in [('replay_seats.json',seats),('scores.json',scores)]:
            (temporary/name).write_text(json.dumps(payload,indent=2,allow_nan=False)+'\n')
        receipt = dict(status='complete',stage=stage,context=context,
            collection_complete_sha256=collection_sha256, previous_complete_sha256=previous_sha256,
            expected_steps=list(expected_steps), artifacts={n:sha256(temporary/n)
                for n in ('bank.pkl','replay_seats.json','scores.json')})
        if context_recovery is not None:
            from ldmr_unidet3d.dataset_context_recovery import verify_recovery
            receipt['context_recovery'] = verify_recovery(collection, collection_sha256,
                context_recovery, context_recovery_sha256)
        (temporary/'complete.json').write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n')
        # Reload with original code before publishing the new stage directory.
        load_dataset_bank(temporary,protocol,stage,scene_counts=scene_counts,
            budget=budget,seed=seed,expected_complete_sha256=sha256(temporary/'complete.json'),
            diagnostic=diagnostic)
        # mkdir guards publication against accidental concurrent duplicate work.
        output.mkdir(exist_ok=False)
        for name in ('bank.pkl','replay_seats.json','scores.json','complete.json'):
            os.replace(temporary/name,output/name)
    return receipt

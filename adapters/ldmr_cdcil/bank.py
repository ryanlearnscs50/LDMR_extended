"""Aligned provenance around the unchanged original LDMR scene-bank selector.

Publication runs in the legacy bank runtime. Reading replay descriptors needs
only this module, allowing native training to consume a sealed bank without
importing the legacy detector. Historical banks lack this receipt and fail shut.
"""
import json
from pathlib import Path
import pickle
from .contract import ORDER,PROTOCOL_ID,stage_spec
from .contexts import replay_context
from .learning_dynamics import scoring_protocol
from ldmr_unidet3d.sequence import sha256,verify_hashes


def replay_seats(directory,stage,digest,*,allow_diagnostic=False,detector="unidet3d"):
    directory=Path(directory).resolve();path=directory/'aligned.json'
    verify_hashes({str(path):digest},'aligned bank receipt')
    receipt=json.loads(path.read_text())
    if (receipt.get('detector','unidet3d')!=detector or receipt.get('version')!=1 or receipt.get('cdcil_protocol_id')!=PROTOCOL_ID
            or receipt.get('stage')!=stage or receipt.get('status')!='complete'
            or receipt.get('analysis_only') and not allow_diagnostic):
        raise ValueError('bank is not a completed aligned bank for the requested stage')
    verify_hashes(receipt['evidence'],'aligned bank evidence')
    original=json.loads((directory/'complete.json').read_text())
    from .ldmr_method import BANK_BUDGET
    bank_context=original.get('context',{})
    expected_counts={str(i):stage_spec(i)['train_scenes'] for i in range(1,7)}
    budget=bank_context.get('budget')
    if (type(budget) is not int or not 0<budget<=BANK_BUDGET
            or not receipt['analysis_only'] and budget!=BANK_BUDGET
            or bank_context.get('scene_counts')!=expected_counts):
        raise ValueError('aligned bank allocation differs from the native method contract')
    if (original.get('stage')!=stage or original.get('status')!='complete'
            or original.get('collection_complete_sha256')!=receipt['collection_sha256']
            or original.get('context',{}).get('protocol_id')!=scoring_protocol().identity
            or original.get('context',{}).get('diagnostic',False)!=receipt['analysis_only']
            or set(original.get('artifacts',{}))!={'bank.pkl','scores.json','replay_seats.json'}):
        raise ValueError('original bank differs from aligned publication')
    verify_hashes({str(directory/n):h for n,h in original['artifacts'].items()},'original bank artifacts')
    if receipt.get('previous'):
        previous=receipt['previous']
        # Verify the chain of aligned publications, not just the legacy pickle.
        replay_seats(previous['directory'],stage-1,previous['sha256'],allow_diagnostic=allow_diagnostic,detector=detector)
        if original.get('previous_complete_sha256')!=sha256(Path(previous['directory'])/'complete.json'):
            raise ValueError('legacy bank chain differs from aligned bank chain')
    elif stage!=1:
        raise ValueError('later aligned bank lacks preceding bank provenance')
    seats=receipt['replay_seats'];protocol=scoring_protocol()
    expected=[];paths=set()
    for seat in seats:
        ctx=seat['context'];saved=ctx['saved_stage'];domain=ctx['dataset']
        if (type(saved) is not int or not 1<=saved<=stage or domain!=ORDER[saved-1]
                or ctx!=replay_context(domain,saved,'revealed')
                or domain not in Path(seat['lidar_path']).parts or seat['lidar_path'] in paths):
            raise ValueError('aligned bank has invalid or duplicate saved scene context')
        paths.add(seat['lidar_path'])
        expected.append(dict(scene_id=protocol.scene_key(domain,Path(seat['lidar_path']).name),save_stage=saved))
    if not seats or len(seats)>budget or json.loads((directory/'replay_seats.json').read_text())!=expected:
        raise ValueError('aligned saved scenes differ from original bank selection')
    verify_hashes({str(path):digest},'aligned bank receipt')
    return seats


def publish(stage,exports_path,collection,collection_sha256,output,*,budget=120,seed=0,
            previous=None,previous_sha256=None,diagnostic=False,expected_steps=None,detector="unidet3d"):
    """Verify aligned LD, run original bank update, publish context-bound seats."""
    from .ld_collection import load
    from ldmr_tr3d.dataset_bank_state import advance_dataset_bank
    protocol=scoring_protocol();stage_spec(stage)
    from .ldmr_method import BANK_BUDGET
    if (type(budget) is not int or not 0<budget<=BANK_BUDGET
            or not diagnostic and budget!=BANK_BUDGET):
        raise ValueError('aligned production banks require the declared 120-seat budget')
    if (stage>1)!=bool(previous) or bool(previous)!=bool(previous_sha256):
        raise ValueError('later aligned bank requires pinned previous aligned bank')
    checked=load(collection,stage,collection_sha256,allow_diagnostic=diagnostic,expected_steps=expected_steps,detector=detector)
    original_previous=None
    if previous:
        previous_seats=replay_seats(previous,stage-1,previous_sha256,allow_diagnostic=diagnostic,detector=detector)
        actual={s['lidar_path'] for s in checked['context']['seats'] if s['save_stage']<stage}
        if actual!={s['lidar_path'] for s in previous_seats}:
            raise ValueError('aligned collection replay differs from prior selected bank')
        original_previous=sha256(Path(previous)/'complete.json')
    exports_path=Path(exports_path).resolve()
    if checked['context']['inputs'].get(str(exports_path))!=sha256(exports_path):
        raise ValueError('bank export manifest differs from measured native annotations')
    exports=json.loads(exports_path.read_text());counts={};records=None
    for i,domain in enumerate(ORDER,1):
        path=Path(exports[domain]['train']).resolve()
        payload=pickle.loads(path.read_bytes())
        if (payload['protocol_id']!=protocol.identity or payload['dataset']!=domain
                or payload['split']!='train' or tuple(payload['global_classes'])!=protocol.global_classes
                or {d:tuple(v) for d,v in payload['dataset_classes'].items()}!=protocol.classes
                or len(payload['records'])!=stage_spec(i)['train_scenes']):
            raise ValueError('bank candidates differ from full native training exports')
        verify_hashes(payload['annotations_sha256'],'bank native annotations')
        counts[i]=len(payload['records'])
        if i<=stage and checked['context']['inputs'].get(str(path))!=sha256(path):
            raise ValueError('bank candidate export differs from measured pool')
        if i==stage:records=payload['records']
    if diagnostic:
        wanted={s['scene_id'] for s in checked['context']['seats'] if s['save_stage']==stage}
        records=[r for r in records if r['sample_idx'] in wanted]
    receipt=advance_dataset_bank(records,protocol,stage,collection,output,
        expected_steps=checked['context']['expected_steps'],collection_sha256=collection_sha256,
        scene_counts=counts,budget=budget,seed=seed,previous=previous,previous_sha256=original_previous,
        diagnostic=diagnostic)
    output=Path(output).resolve();collection=Path(collection).resolve()
    by_id={(s['scene_id'],s['save_stage']):s for s in checked['context']['seats']}
    seats=[]
    for row in json.loads((output/'replay_seats.json').read_text()):
        seat=by_id[row['scene_id'],row['save_stage']]
        seats.append(dict(lidar_path=seat['lidar_path'],context=replay_context(seat['dataset'],seat['save_stage'],'revealed')))
    evidence={str(output/'complete.json'):sha256(output/'complete.json'),
              str(collection/'complete.json'):collection_sha256}
    complete=json.loads((collection/'complete.json').read_text())
    evidence.update({str(collection/n):h for n,h in complete['artifacts'].items()})
    evidence.update({str(collection/n):h for n,h in complete['aligned_reviews'].items()})
    evidence.update(complete['checkpoints'])
    for group in ('inputs','sources'):evidence.update(checked['context'][group])
    payload=dict(detector=detector,version=1,status='complete',cdcil_protocol_id=PROTOCOL_ID,stage=stage,
        analysis_only=diagnostic,collection_sha256=collection_sha256,evidence=evidence,replay_seats=seats,
        previous=dict(directory=str(Path(previous).resolve()),sha256=previous_sha256) if previous else None)
    with (output/'aligned.json').open('x') as stream:json.dump(payload,stream,indent=2,allow_nan=False)
    digest=sha256(output/'aligned.json')
    replay_seats(output,stage,digest,allow_diagnostic=diagnostic,detector=detector)
    return dict(path=str(output),sha256=digest,seats=len(seats),analysis_only=diagnostic)

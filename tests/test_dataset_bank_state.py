"""Original-bank persistence and strict staged reuse with synthetic LD fixtures."""
import json
from pathlib import Path
import sys
sys.path[:0]=[str(Path(__file__).resolve().parents[1]),str(Path(__file__).resolve().parents[1]/'adapters')]
import pytest
from ldmr_tr3d.dataset_bank_state import advance_dataset_bank,load_dataset_bank
from ldmr_unidet3d.dataset_learning_dynamics import DatasetLDProtocol,score_dataset_design2
from ldmr_unidet3d.collection import context_digest
from ldmr_unidet3d.sequence import sha256
from ldmr_unidet3d.trajectories import write_snapshot
from test_dataset_learning_dynamics import protocol,records,snapshot


def seal(directory,p,stage,pool,diagnostic=False):
    directory.mkdir()
    for name in ('source.py','input.bin','zero.pth','one.pth'):
        (directory/name).write_text(name)
    checkpoints={str(directory/n):sha256(directory/n) for n in ('zero.pth','one.pth')}
    context=dict(protocol_id=p.identity,stage=stage,expected_steps=[0,1],
        diagnostic_scene_limit=2 if diagnostic else None,
        inputs={str(directory/'input.bin'):sha256(directory/'input.bin')},
        sources={str(directory/'source.py'):sha256(directory/'source.py')},
        seats=[dict(scene_id=r['sample_idx'],save_stage=s,dataset=r['dataset'],
            lidar_path=r['lidar_points']['lidar_path'],
            boxes=r['annos']['gt_boxes_upright_depth'].tolist(),
            labels=r['annos']['class'].tolist()) for r,s in pool])
    digest=context_digest(context)
    values=[snapshot(p,stage,k,pool) for k in (0,1)]
    artifacts={}
    for value,ckpt in zip(values,checkpoints.values()):
        value.update(measurement_sha256=digest,checkpoint_sha256=ckpt)
        name=f'snapshot_{value["step"]}.json'
        artifacts[name]=write_snapshot(directory/name,value,DatasetLDProtocol(p))
    (directory/'context.json').write_text(json.dumps(context))
    (directory/'scores.json').write_text(json.dumps(score_dataset_design2(values,p,[0,1])))
    artifacts.update({n:sha256(directory/n) for n in ('context.json','scores.json')})
    (directory/'complete.json').write_text(json.dumps(dict(status='complete',
        measurement_sha256=digest,steps=[0,1],seats=len(pool),artifacts=artifacts,
        checkpoints=checkpoints,diagnostic_scene_limit=context['diagnostic_scene_limit'])))
    return sha256(directory/'complete.json')


def test_two_saved_original_bank_transitions_and_policy_checks(tmp_path):
    p=protocol();counts={s:2 for s in range(1,7)}
    old=records(p,'scannet');first=tmp_path/'ld1';out1=tmp_path/'bank1'
    digest=seal(first,p,1,[(r,1) for r in old])
    advance_dataset_bank(old,p,1,first,out1,expected_steps=[0,1],collection_sha256=digest,
        scene_counts=counts,budget=2)
    receipt=sha256(out1/'complete.json')
    bank=load_dataset_bank(out1,p,1,scene_counts=counts,budget=2,seed=200,
        expected_complete_sha256=receipt)
    assert len(bank.list_memory_entries())==2
    old_hash=sha256(out1/'bank.pkl')
    current=records(p,'arkitscenes')
    second=tmp_path/'ld2';out2=tmp_path/'bank2'
    pool=[(e['snapshot']['data_info'],e['save_stage']) for e in bank.list_memory_entries()]+[(r,2) for r in current]
    digest2=seal(second,p,2,pool)
    advance_dataset_bank(current,p,2,second,out2,expected_steps=[0,1],collection_sha256=digest2,
        scene_counts=counts,budget=2,previous=out1,previous_sha256=receipt)
    restored=load_dataset_bank(out2,p,2,scene_counts=counts,budget=2,seed=200,
        expected_complete_sha256=sha256(out2/'complete.json'))
    assert {e['save_stage'] for e in restored.list_memory_entries()}=={1,2}
    assert sha256(out1/'bank.pkl')==old_hash
    with pytest.raises(ValueError,match='policy or protocol'):
        load_dataset_bank(out1,p,1,scene_counts=counts,budget=3,seed=200,
            expected_complete_sha256=receipt)
    with pytest.raises(ValueError,match='refusing to overwrite'):
        advance_dataset_bank(old,p,1,first,out1,expected_steps=[0,1],collection_sha256=digest,
            scene_counts=counts,budget=2)
    (out2/'replay_seats.json').write_text('[]')
    with pytest.raises(ValueError,match='changed or missing'):
        load_dataset_bank(out2,p,2,scene_counts=counts,budget=2,seed=200,
            expected_complete_sha256=sha256(out2/'complete.json'))


def test_diagnostic_bank_cannot_be_reused_as_full_and_invalid_geometry_never_publishes(tmp_path):
    p=protocol();counts={s:2 for s in range(1,7)};rows=records(p,'scannet')
    ld=tmp_path/'ld';out=tmp_path/'bank'
    digest=seal(ld,p,1,[(r,1) for r in rows],diagnostic=True)
    with pytest.raises(ValueError,match='diagnostic'):
        advance_dataset_bank(rows,p,1,ld,out,expected_steps=[0,1],collection_sha256=digest,
            scene_counts=counts,budget=2)
    assert not out.exists()
    advance_dataset_bank(rows,p,1,ld,out,expected_steps=[0,1],collection_sha256=digest,
        scene_counts=counts,budget=2,diagnostic=True)
    with pytest.raises(ValueError,match='policy or protocol'):
        load_dataset_bank(out,p,1,scene_counts=counts,budget=2,seed=200,
            expected_complete_sha256=sha256(out/'complete.json'))
    rows[0]['annos']['gt_boxes_upright_depth'][0,0]+=1
    with pytest.raises(ValueError,match='geometry or labels'):
        advance_dataset_bank(rows,p,1,ld,tmp_path/'bad',expected_steps=[0,1],collection_sha256=digest,
            scene_counts=counts,budget=2,diagnostic=True)
    assert not (tmp_path/'bad').exists()

"""Retain original LDMR scoring with overlapping, non-prefix native labels."""
import copy
import sys
from pathlib import Path
import numpy as np
import pytest
sys.path[:0]=[str(Path(__file__).resolve().parents[1]),str(Path(__file__).resolve().parents[1]/'adapters')]
from ldmr_unidet3d.dataset_protocol import DatasetIncrementalProtocol,DATASET_ORDER
from ldmr_unidet3d.dataset_learning_dynamics import (DatasetLDProtocol,score_dataset_design2,dataset_review_weights,dataset_review_indices,validate_dataset_trajectory)
from ldmr_unidet3d.learning_dynamics import reference_functions
from ldmr_tr3d.dataset_ld_bank import make_dataset_bank,update_dataset_bank
from ldmr_tr3d.dataset_ld_bank import update_dataset_bank_from_collection


def protocol():
    classes={d:['chair',d] for d in DATASET_ORDER}
    classes['scannet']=['z_old','chair'];classes['arkitscenes']=['chair','a_new']
    return DatasetIncrementalProtocol(classes)


def records(p,dataset):
    result=[]
    for name in ('same.bin','second.bin'):
        sid=p.scene_key(dataset,name)
        labels=np.asarray(p.local_to_global[dataset],dtype=np.int64)
        result.append(dict(sample_idx=sid,point_cloud=dict(lidar_idx=sid),dataset=dataset,lidar_points=dict(lidar_path='/fixture/'+dataset+'/'+name),annos=dict(gt_num=2,gt_boxes_upright_depth=np.array([[0,0,0,1,1,1],[2,2,2,1,1,1]],dtype=np.float32),**{'class':labels})))
    return result


def snapshot(p,stage,step,pool):
    seats=[]
    for record,saved in pool:
        classes={}
        for cid in p.local_to_global[p.current_dataset(saved)]:
            # Shared chair remains stable on replay; z_old forgets despite
            # its global ID being outside the first len(old_classes) rows.
            tp=(1 if step else 0) if saved==stage else (0 if p.global_classes[cid]=='z_old' and step else 1)
            classes[str(cid)]=dict(tp=tp,fp=0,fn=1-tp,denom=1,gt_count=1,tp_count=tp,dt_count=tp,q=2*tp/(2*tp+1-tp+1e-9),count=1)
        seats.append(dict(scene_id=record['sample_idx'],save_stage=saved,classes=classes))
    return dict(version=1,protocol_id=p.identity,stage=stage,step=step,checkpoint_sha256=str(step+1)*64,measurement_sha256='c'*64,iou_thr=.25,q_metric='f1',eps=1e-9,seats=seats)


def test_original_scorer_review_weights_and_coverage_with_overlapping_labels():
    p=protocol();old=records(p,'scannet');current=records(p,'arkitscenes');pool=[(r,1) for r in old]+[(r,2) for r in current]
    snapshots=[snapshot(p,2,k,pool) for k in (0,1)]
    metrics=validate_dataset_trajectory(snapshots,p,[0,1])
    result=score_dataset_design2(snapshots,p,[0,1])
    expected=reference_functions()['scoring']['compute_learning_dynamics_design1_scores'](metrics,class_ids=sorted(set(p.local_to_global['scannet'])|set(p.local_to_global['arkitscenes'])),new_classes=list(p.local_to_global['arkitscenes']),q_metric='f1',eps=1e-9,design_version=2)
    assert result==expected
    weights=dataset_review_weights(snapshots,p,[0,1])['weights_by_uid']
    assert len(weights)==2 and all(w>1 for w in weights.values())
    replay=[dict(r,is_replay=True,replay_from_stage=1) for r in old]
    indices,summary=dataset_review_indices(current+replay,weights,seed=200,stage=2,review_k=1)
    assert set(indices)>=set(range(2,4))
    bad=copy.deepcopy(snapshots);bad[1]['seats'].pop()
    with pytest.raises(ValueError):score_dataset_design2(bad,p,[0,1])
    bad=copy.deepcopy(snapshots);bad[1]['seats'][0]['scene_id']=p.scene_key('s3dis','same.bin')
    with pytest.raises(ValueError):score_dataset_design2(bad,p,[0,1])


def test_original_bank_updates_dataset_qualified_scenes_and_saved_visibility():
    p=protocol();bank=make_dataset_bank(p,{s:2 for s in range(1,7)},budget=2,seed=200)
    old=records(p,'scannet');s1=[snapshot(p,1,k,[(r,1) for r in old]) for k in (0,1)]
    update_dataset_bank(bank,old,p,1,s1,[0,1])
    assert len(bank.list_memory_entries())==2
    current=records(p,'arkitscenes');pool=[(e['snapshot']['data_info'],1) for e in bank.list_memory_entries()]+[(r,2) for r in current]
    s2=[snapshot(p,2,k,pool) for k in (0,1)]
    update_dataset_bank(bank,current,p,2,s2,[0,1])
    entries=bank.list_memory_entries()
    assert len(entries)==2 and {e['save_stage'] for e in entries}=={1,2}
    for entry in entries:
        native=p.local_to_global[p.current_dataset(entry['save_stage'])]
        assert set(entry['snapshot']['data_info']['annos']['class'])<=set(native)


def seal_fixture(directory,p,rows,diagnostic=None):
    """Synthetic measurements test receipt validation, not detector accuracy."""
    import json
    from ldmr_unidet3d.sequence import sha256
    from ldmr_unidet3d.collection import context_digest
    from ldmr_unidet3d.trajectories import write_snapshot
    directory.mkdir()
    for name in ('input.bin','source.py','zero.pth','one.pth'):
        (directory/name).write_text(name)
    checkpoints={str(directory/name):sha256(directory/name) for name in ('zero.pth','one.pth')}
    seats=[dict(scene_id=r['sample_idx'],save_stage=1,dataset=r['dataset'],
        lidar_path=r['lidar_points']['lidar_path'],boxes=r['annos']['gt_boxes_upright_depth'].tolist(),
        labels=r['annos']['class'].tolist()) for r in rows]
    context=dict(protocol_id=p.identity,stage=1,expected_steps=[0,1],seats=seats,
        diagnostic_scene_limit=diagnostic,inputs={str(directory/'input.bin'):sha256(directory/'input.bin')},
        sources={str(directory/'source.py'):sha256(directory/'source.py')})
    digest=context_digest(context)
    snapshots=[snapshot(p,1,k,[(r,1) for r in rows]) for k in (0,1)]
    artifacts={}
    for value,checkpoint in zip(snapshots,checkpoints.values()):
        value['measurement_sha256']=digest;value['checkpoint_sha256']=checkpoint
        name=f'snapshot_{value["step"]}.json'
        artifacts[name]=write_snapshot(directory/name,value,DatasetLDProtocol(p))
    (directory/'context.json').write_text(json.dumps(context))
    (directory/'scores.json').write_text(json.dumps(score_dataset_design2(snapshots,p,[0,1])))
    artifacts.update({name:sha256(directory/name) for name in ('context.json','scores.json')})
    complete=dict(status='complete',measurement_sha256=digest,steps=[0,1],seats=len(rows),
        diagnostic_scene_limit=diagnostic,checkpoints=checkpoints,artifacts=artifacts)
    (directory/'complete.json').write_text(json.dumps(complete))
    return sha256(directory/'complete.json')


def test_sealed_collection_updates_original_bank_but_rejects_geometry_drift(tmp_path):
    p=protocol();rows=records(p,'scannet');directory=tmp_path/'measured'
    digest=seal_fixture(directory,p,rows)
    bank=make_dataset_bank(p,{s:2 for s in range(1,7)},budget=2)
    bad=copy.deepcopy(rows);bad[0]['annos']['gt_boxes_upright_depth'][0,0]+=1
    with pytest.raises(ValueError,match='geometry or labels'):
        update_dataset_bank_from_collection(bank,bad,p,1,directory,
            expected_steps=[0,1],expected_complete_sha256=digest)
    assert bank.list_memory_entries()==[]
    update_dataset_bank_from_collection(bank,rows,p,1,directory,
        expected_steps=[0,1],expected_complete_sha256=digest)
    assert len(bank.list_memory_entries())==2


def test_sealed_collection_rejects_partial_diagnostic_changed_and_wrong_schedule(tmp_path):
    from ldmr_unidet3d.dataset_collection import load_dataset_collection
    p=protocol();rows=records(p,'scannet');directory=tmp_path/'measured'
    digest=seal_fixture(directory,p,rows,diagnostic=2)
    def load(**kwargs):
        return load_dataset_collection(directory,p,1,expected_steps=[0,1],
            expected_complete_sha256=digest,**kwargs)
    with pytest.raises(ValueError,match='diagnostic'):load()
    assert len(load(allow_diagnostic=True)['snapshots'])==2
    with pytest.raises(ValueError,match='boundaries'):
        load_dataset_collection(directory,p,1,expected_steps=[0,15,180],
            expected_complete_sha256=digest,allow_diagnostic=True)
    (directory/'snapshot_1.json').write_text('{}')
    with pytest.raises(ValueError,match='integrity|changed|hash'):load(allow_diagnostic=True)
    (directory/'complete.json').unlink()
    with pytest.raises((ValueError,FileNotFoundError)):load(allow_diagnostic=True)

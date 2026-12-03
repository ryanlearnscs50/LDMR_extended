import numpy as np
import pytest
from ldmr_cdcil.tr3d_neutral import neutral_record


def test_neutral_origin_yaw_and_axis_envelope():
    gravity=np.array([[1,2,3,4,2,6,np.pi/2]],np.float32)
    rotated=neutral_record('arkitscenes','a/b.bin',gravity,np.array([3]),np.array([.8]))
    assert rotated['with_yaw'] and rotated['scene']=='b'
    np.testing.assert_allclose(rotated['boxes'][0],[1,2,0,4,2,6,np.pi/2])
    axis=neutral_record('scannet','a/b.bin',gravity,np.array([3]),np.array([.8]))
    assert not axis['with_yaw']
    np.testing.assert_allclose(axis['boxes'][0],[1,2,0,2,4,6,0],atol=1e-6)
    np.testing.assert_array_equal(gravity[0,:3],[1,2,3])


def test_empty_neutral_and_invalid_scores():
    record=neutral_record('multiscan','empty.bin',np.empty((0,6)),np.array([],dtype=int),np.array([]))
    assert record['boxes'].shape==(0,7)
    with pytest.raises(ValueError):
        neutral_record('multiscan','x.bin',np.ones((1,6)),np.array([0]),np.array([float('nan')]))


def test_scoring_bridge_keeps_pooled_and_domain_averages_separate(tmp_path,monkeypatch):
    import json,sys,types
    from ldmr_cdcil.contract import ORDER,PROTOCOL_ID
    from ldmr_cdcil.preflight import sha256
    from ldmr_cdcil.tr3d_score import score
    paths=[]
    for name in ('gt','checkpoint','pass0','pass1'):
        p=tmp_path/name;p.write_text(name);paths.append(p)
    payload=dict(status='export_complete_scoring_pending',detector='tr3d',protocol_id=PROTOCOL_ID,
        stage=6,analysis_only=False,passes=[dict(path=str(p),sha256=sha256(p)) for p in paths[2:]],
        gt=str(paths[0]),gt_sha256=sha256(paths[0]),checkpoint=str(paths[1]),checkpoint_sha256=sha256(paths[1]),
        method='pseudo',method_id='fixture',reference_binary_gt_parity='not_verified',prediction_geometry='fixture')
    receipt=tmp_path/'receipt.json';receipt.write_text(json.dumps(payload))
    calls=[]
    def score_one(gt,pred,allow_missing):
        assert not allow_missing;calls.append(pred)
        row={'pooled/n_scenes':1068,'pooled/n_classes_total':99,'pooled/n_classes_scored':96,
             'pooled/mAP_0.25':.2*len(calls),'pooled/mAP_0.50':.1*len(calls)}
        for i,d in enumerate(ORDER):
            for t in ('0.25','0.50'):row[f'{d}/mAP_{t}']=(i+1)/10
        return row
    for package in ('protocol','incremental'):monkeypatch.setitem(sys.modules,package,types.ModuleType(package))
    scorer=types.ModuleType('protocol.score');scorer.score_one=score_one
    conversion=types.ModuleType('incremental.eval_stage');conversion._denan=lambda x:x
    monkeypatch.setitem(sys.modules,'protocol.score',scorer)
    monkeypatch.setitem(sys.modules,'incremental.eval_stage',conversion)
    result=score(receipt,tmp_path/'result.json')
    assert result['mean']['pooled/mAP_0.25']==pytest.approx(.3)
    assert result['dataset_arithmetic_average']['mAP_0.25']==pytest.approx(.35)
    assert result['reference_binary_gt_parity']=='not_verified' and len(calls)==2
    payload['analysis_only']=True;receipt.write_text(json.dumps(payload))
    with pytest.raises(ValueError,match='complete two-pass'):score(receipt,tmp_path/'bad.json')

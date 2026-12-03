from copy import deepcopy
import numpy as np
import pytest
from ldmr_cdcil.contract import ORDER,PROTOCOL_ID,stage_spec
from ldmr_cdcil.contexts import prediction_context,replay_context
from ldmr_cdcil.ld_context import validate_context
from ldmr_cdcil.learning_dynamics import scoring_protocol
from ldmr_unidet3d.reviewing import review_boundaries


def context(stage=2):
    protocol=scoring_protocol();seats=[];geometry=[]
    for saved,domain in enumerate(ORDER[:stage],1):
        path=f'/data/{domain}/scene.bin'
        seats.append(dict(scene_id=protocol.scene_key(domain,'scene.bin'),save_stage=saved,dataset=domain,
            lidar_path=path,boxes=[[0,0,0,1,1,1]],box_dim=6,labels=[protocol.local_to_global[domain][0]],
            target_context=replay_context(domain,saved,'native')))
        geometry.append(dict(lidar_path=path,lidar_points=dict(lidar_path=path),super_pts_path=path+'.sp'))
    return dict(version=2,cdcil_protocol_id=PROTOCOL_ID,protocol_id=protocol.identity,stage=stage,
        expected_steps=review_boundaries(stage_spec(stage)['epochs']),prediction_context=prediction_context(stage,list(ORDER[:stage])),
        seats=seats,geometry=geometry,iou_thr=.25,q_metric='f1',eps=1e-9,diagnostic_scene_limit=1)


@pytest.mark.parametrize('stage',range(1,7))
def test_context_accepts_each_exact_stage_and_requires_explicit_diagnostics(stage):
    c=context(stage)
    assert validate_context(c,stage,allow_diagnostic=True)==c
    with pytest.raises(ValueError,match='diagnostic'):validate_context(c,stage)


@pytest.mark.parametrize('mutation',[
    lambda c:c.update(cdcil_protocol_id='old'),
    lambda c:c.update(expected_steps=[0,1]),
    lambda c:c['geometry'][0].update(ann_info={}),
    lambda c:c['seats'][0].update(target_context=replay_context('scannet',2,'native')),
    lambda c:c['seats'][0].update(lidar_path='/wrong/scannet/x.bin'),
    lambda c:c['seats'][0].update(labels=[999]),
    lambda c:c['seats'].append(c['seats'][0]),
    lambda c:c.update(diagnostic_scene_limit=None),
])
def test_context_rejects_unaligned_leaking_incomplete_or_mismatched_seats(mutation):
    c=context();mutation(c)
    with pytest.raises(ValueError):validate_context(c,2,allow_diagnostic=True)


def test_short_online_schedule_is_never_implicitly_enabled():
    from ldmr_cdcil.ld_online import AlignedLDReviewHook
    with pytest.raises(ValueError,match='diagnostic only'):
        AlignedLDReviewHook('/missing','x',diagnostic_steps=[0,1])


def test_stage1_completion_accepts_legitimately_empty_review_manifest(tmp_path,monkeypatch):
    import json
    from types import SimpleNamespace
    from ldmr_cdcil import ld_online as module
    from ldmr_unidet3d.sequence import sha256
    hook=module.AlignedLDReviewHook('/unused','x',allow_diagnostic=True)
    hook.steps=[0,1];hook.snapshots=[dict(step=0),dict(step=1)]
    hook.output=tmp_path;hook.rank=0;hook.stage=1;hook.digest='c'*64
    hook.context=dict(seats=[{}],diagnostic_scene_limit=1)
    (tmp_path/'context.json').write_text('{}')
    (tmp_path/'checkpoint.pth').write_bytes(b'fixture')
    hook.checkpoints={str(tmp_path/'checkpoint.pth'):sha256(tmp_path/'checkpoint.pth')}
    hook._verify=lambda:None
    monkeypatch.setattr(module,'score_dataset_design2',lambda *args:{})
    hook.observer=SimpleNamespace(close=lambda:None)
    hook.after_train(None)
    complete=json.loads((tmp_path/'complete.json').read_text())
    assert complete['status']=='complete' and complete['aligned_reviews']=={}


def test_probe_module_registers_annotation_free_geometry_transform():
    import ldmr_cdcil.ld_online
    from mmdet3d.registry import TRANSFORMS
    assert TRANSFORMS.get('LDMRCompactSuperpoints') is not None

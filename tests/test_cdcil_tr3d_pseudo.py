from copy import deepcopy
import json
import numpy as np
import pytest
import torch
from ldmr_cdcil.contract import stage_spec, manifest, PROTOCOL_ID
from ldmr_cdcil.contexts import prediction_context
from ldmr_cdcil.tr3d_pseudo import write,load,validate,validate_teacher,merge,method_id
from ldmr_cdcil.tr3d_transition import HEAD_W,HEAD_B
from ldmr_cdcil.preflight import sha256


def teacher(stage=1):
    n=len(stage_spec(stage)['classes'])
    return dict(state_dict={HEAD_W:torch.zeros(4,n),HEAD_B:torch.zeros(1,n)},
                meta=dict(analysis_only=True))


@pytest.fixture
def artifact(tmp_path):
    point=tmp_path/'arkitscenes'/'x.bin';point.parent.mkdir();point.write_bytes(b'points')
    config=tmp_path/'config.py';config.write_text('configuration')
    checkpoint=tmp_path/'teacher.pth';torch.save(teacher(),checkpoint)
    path=tmp_path/'pseudo.json'
    predictions={str(point):dict(boxes=[],labels=[],scores=[])}
    digest=write(path,2,predictions,[point],checkpoint,config,[config],[config],analysis_only=True)
    return path,digest,point,checkpoint,config


def test_roundtrip_and_diagnostic_guard(artifact):
    path,digest,point,checkpoint,_=artifact
    with pytest.raises(ValueError,match='diagnostic'):
        load(path,digest,2,[point],sha256(checkpoint))
    p=load(path,digest,2,[point],sha256(checkpoint),allow_diagnostic=True)
    assert p['teacher_input_fields']==['points'] and p['detector']=='tr3d'
    assert p['predictions'][str(point)]['labels']==[]


@pytest.mark.parametrize('key,value',[
    ('detector','unidet3d'),('stage',3),('teacher_method','pseudo'),('teacher_sha256','wrong'),
    ('coordinates','bottom_center'),('teacher_input_fields',['points','superpoints']),
    ('readout',{}),('teacher_context',{}),('policy',{})])
def test_wrong_identity_rejected(artifact,key,value):
    path,_,point,checkpoint,_=artifact
    p=json.loads(path.read_text());p[key]=value
    with pytest.raises(ValueError,match='mismatch'):
        validate(p,2,[point],sha256(checkpoint),allow_diagnostic=True)


def test_coverage_and_dependency_mutation(artifact):
    path,digest,point,checkpoint,config=artifact
    p=json.loads(path.read_text());p['predictions']={}
    with pytest.raises(ValueError,match='exact training'):
        validate(p,2,[point],sha256(checkpoint),allow_diagnostic=True)
    config.write_text('changed')
    with pytest.raises(ValueError,match='changed'):
        load(path,digest,2,[point],sha256(checkpoint),allow_diagnostic=True)


def test_complete_teacher_exposure_and_detector_identity():
    ckpt=teacher();spec=stage_spec(1)
    with pytest.raises(ValueError,match='completed'):validate_teacher(ckpt,1,'fine_tuning')
    ckpt['meta']=dict(cdcil_protocol_id=PROTOCOL_ID,cdcil_detector='tr3d',cdcil_stage=1,
        cdcil_method='fine_tuning',cdcil_method_id=method_id('fine_tuning'),
        epoch=spec['epochs'],iter=spec['optimizer_steps'])
    validate_teacher(ckpt,1,'fine_tuning')
    for key,value in [('iter',2),('cdcil_detector','unidet3d'),('analysis_only',True),('initialization_only',True)]:
        bad=deepcopy(ckpt);bad['meta'][key]=value
        with pytest.raises(ValueError):validate_teacher(bad,1,'fine_tuning')


@pytest.mark.parametrize('stage',range(2,7))
def test_merge_preserves_native_gt_and_yaw_maps_old_names(tmp_path,stage):
    context=prediction_context(stage-1,[stage_spec(stage)['dataset']])
    native=manifest()['datasets_classes'][stage_spec(stage)['dataset']]
    eligible=[n for n in context['source_classes'] if n not in native]
    assert eligible
    name=eligible[0];old=context['source_classes'].index(name)
    shared=next((n for n in context['source_classes'] if n in native),None)
    boxes=[[10,10,10,2,1,1,.7],[0,0,0,1,1,1,0]]
    labels=[old,old];scores=[.99,.99]
    if shared:
        boxes.append([20,20,20,1,1,1,0]);labels.append(context['source_classes'].index(shared));scores.append(.99)
    path=str(tmp_path/'scene.bin')
    payload=dict(teacher_context=context,predictions={path:dict(boxes=boxes,labels=labels,scores=scores)})
    gt=np.array([[0,0,0,1,1,1,.2]],np.float32)
    gt_labels=np.array([stage_spec(stage)['classes'].index(native[0])])
    merged,merged_labels,count=merge(payload,stage,path,gt,gt_labels)
    assert count==1
    np.testing.assert_array_equal(merged[:1],gt)
    np.testing.assert_array_equal(merged_labels[:1],gt_labels)
    np.testing.assert_allclose(merged[1],boxes[0])
    assert merged_labels[1]==stage_spec(stage)['classes'].index(name)


def test_pseudo_configuration_requires_own_production_teacher():
    from ldmr_cdcil.tr3d_pseudo_configuration import configure
    cfg=dict(cdcil=dict(detector='tr3d',stage=1,method='fine_tuning',production_ready=False))
    result=configure(cfg)
    assert result['cdcil']['method']=='pseudo' and not result['cdcil']['production_ready']
    assert cfg['cdcil']['method']=='fine_tuning'
    cfg['cdcil']['stage']=2
    with pytest.raises(ValueError,match='preceding teacher'):configure(cfg)
    with pytest.raises(ValueError,match='own-method'):
        configure(cfg,dict(teacher_method='fine_tuning'))
    with pytest.raises(ValueError,match='own-method'):
        configure(cfg,dict(teacher_method='pseudo',allow_diagnostic=True))

from copy import deepcopy
import pytest
from ldmr_cdcil.contract import PROTOCOL_ID,stage_spec
from ldmr_cdcil.ldmr_method import exposure,identity,validate_completed


@pytest.mark.parametrize('stage',range(1,7))
def test_full_ldmr_identity_includes_replay_steps(stage):
    seats=0 if stage==1 else 120
    e=exposure(stage,seats)
    assert e['current_steps_per_epoch']==stage_spec(stage)['steps_per_epoch']
    assert e['steps_per_epoch']==e['current_steps_per_epoch']+(30 if stage>1 else 0)
    meta=dict(cdcil_protocol_id=PROTOCOL_ID,cdcil_stage=stage,cdcil_method='ldmr',cdcil_method_id=identity(),
              cdcil_replay_seats=seats,cdcil_exposure=e,epoch=stage_spec(stage)['epochs'],iter=e['optimizer_steps'])
    assert validate_completed(meta,stage)==e
    for key,value in [('analysis_only',True),('cdcil_method','pseudo'),('cdcil_method_id','other'),('iter',e['optimizer_steps']-1)]:
        bad=deepcopy(meta);bad[key]=value
        with pytest.raises(ValueError):validate_completed(bad,stage)
    if stage>1:
        bad=deepcopy(meta);bad['iter']=stage_spec(stage)['optimizer_steps']
        with pytest.raises(ValueError):validate_completed(bad,stage)


@pytest.mark.parametrize('stage,seats',[(1,1),(2,0),(2,121),(2,True),(2,-1)])
def test_invalid_banks_cannot_define_ldmr_exposure(stage,seats):
    with pytest.raises(ValueError):exposure(stage,seats)


def test_every_saved_seat_has_a_weighted_draw_beyond_coverage():
    for seats in range(1,121):
        e=exposure(2,seats)
        assert e['replay_requested_draws']==2*seats
        assert e['replay_padded_draws']>=2*seats and e['replay_padded_draws']%8==0


def test_hook_refuses_to_stamp_without_validated_exposure():
    from ldmr_cdcil.ldmr_hooks import LDMRCDCILCheckpointHook
    with pytest.raises(ValueError,match='before exposure validation'):
        LDMRCDCILCheckpointHook(2).before_save_checkpoint(None,{})


def test_hook_stamps_method_and_preserves_diagnostic_rejection():
    from ldmr_cdcil.ldmr_hooks import LDMRCDCILCheckpointHook
    hook=LDMRCDCILCheckpointHook(2);hook.exposure=exposure(2,1)
    checkpoint=dict(meta=dict(epoch=stage_spec(2)['epochs'],iter=hook.exposure['optimizer_steps'],analysis_only=True))
    hook.before_save_checkpoint(None,checkpoint)
    assert checkpoint['meta']['cdcil_method']=='ldmr'
    with pytest.raises(ValueError):validate_completed(checkpoint['meta'],2)


@pytest.mark.parametrize('stage', range(1,7))
def test_shared_method_dispatch_uses_extra_replay_exposure(stage):
    from ldmr_cdcil import methods
    e=exposure(stage,0 if stage==1 else 120)
    meta=dict(cdcil_protocol_id=PROTOCOL_ID,cdcil_stage=stage,cdcil_method='ldmr',
              cdcil_method_id=identity(),cdcil_replay_seats=e['replay_seats'],
              cdcil_exposure=e,epoch=stage_spec(stage)['epochs'],iter=e['optimizer_steps'])
    assert methods.method_id('ldmr')==identity()
    assert methods.validate_completed(meta,stage,'ldmr')==e
    with pytest.raises(ValueError):methods.validate_completed(meta,stage,'pseudo')


@pytest.mark.parametrize('stage', range(1,7))
def test_composed_ldmr_stage_preserves_native_recipe_and_mask_subclass(tmp_path,monkeypatch,stage):
    import json
    from ldmr_cdcil import bank,ld_context,pseudo_artifact,pseudo_targets,mask_pseudo
    from ldmr_cdcil.configuration import training_config
    from ldmr_cdcil.ldmr_configuration import configure
    from ldmr_cdcil.contract import ORDER
    from ldmr_cdcil.contexts import replay_context
    from ldmr_cdcil.preflight import sha256
    roots={d:str(tmp_path/d) for d in ORDER}
    cfg=training_config(stage,roots,tmp_path/'work',tmp_path/'backbone',
        previous=tmp_path/'previous' if stage>1 else None,workers=0)
    seats=[] if stage==1 else [dict(lidar_path=str(tmp_path/'scannet/scene.bin'),context=replay_context('scannet',1,'revealed'))]
    monkeypatch.setattr(bank,'replay_seats',lambda *a:seats)
    monkeypatch.setattr(ld_context,'validate_context',lambda *a:None)
    monkeypatch.setattr(pseudo_artifact,'load',lambda *a,**kw:None)
    asset=tmp_path/'asset';asset.write_bytes(b'fixture')
    hashes={str(asset):sha256(asset)}
    plan=dict(seed=0,sources=hashes,inputs=hashes,seats=[dict(lidar_path=s['lidar_path'],dataset='scannet',save_stage=1) for s in seats])
    path=tmp_path/'context.json';path.write_text(json.dumps(plan))
    context=dict(path=str(path),sha256=sha256(path))
    options=None if stage==1 else dict(stage=stage,teacher_method='ldmr',path='artifact',artifact_sha256='hash',expected_points=[],teacher_sha256='teacher')
    result=configure(cfg,roots,context,artifact_options=options,bank=dict(path='bank',sha256='hash') if stage>1 else None)
    assert result.cdcil.method=='ldmr' and result.cdcil.method_id==identity()
    assert result.train_cfg==cfg.train_cfg and result.optim_wrapper==cfg.optim_wrapper
    assert result.param_scheduler==cfg.param_scheduler
    assert [h['type'] for h in result.custom_hooks]==['EmptyCacheHook','LDMRCDCILCheckpointHook','AlignedLDReviewHook']
    assert cfg.cdcil.method=='fine_tuning'
    if stage>1:
        assert result.train_dataloader.dataset.current.type==cfg.train_dataloader.dataset.type
        assert result.train_dataloader.sampler.replay_draws==2
        for template in result.train_dataloader.dataset.replay_templates:
            assert not any('Pseudo' in t['type'] for t in template.pipeline)
        if stage==3:assert result.model.type=='CDCILMaskPseudoUniDet3D'
        options['teacher_method']='pseudo'
        with pytest.raises(ValueError,match='requested method'):configure(cfg,roots,context,artifact_options=options,bank=dict(path='bank',sha256='hash'))
        plan['seats']=[];path.write_text(json.dumps(plan));context['sha256']=sha256(path)
        with pytest.raises(ValueError,match='observation seats'):configure(cfg,roots,context,artifact_options=options,bank=dict(path='bank',sha256='hash'))


def test_unwired_sequence_cannot_accidentally_launch_ldmr(tmp_path):
    from ldmr_cdcil.sequence import prepare
    with pytest.raises(ValueError,match='orchestration'):
        prepare({},'missing','missing',tmp_path/'output',method='ldmr')
    assert not (tmp_path/'output').exists()

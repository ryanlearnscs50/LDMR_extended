"""Driver failure boundaries with synthetic stage checkpoints, no training claims."""
import json
from pathlib import Path
import pytest
import torch
from ldmr_cdcil import sequence,ldmr_sequence
from ldmr_cdcil.contract import stage_spec,PROTOCOL_ID
from ldmr_cdcil.methods import method_id
from ldmr_cdcil.ldmr_method import exposure
from ldmr_cdcil.preflight import sha256


@pytest.mark.parametrize('failure',[None,'context','train','bank'])
def test_ldmr_driver_requires_bank_before_next_stage(tmp_path,monkeypatch,failure):
    from incremental import head_surgery
    backbone=tmp_path/'backbone';backbone.write_bytes(b'fixture')
    monkeypatch.setattr(sequence,'REFERENCE_BACKBONE_SHA256',sha256(backbone))
    receipt=dict(method='ldmr',method_id=method_id('ldmr'),status='prepared_not_trained',
        backbone=str(backbone),backbone_sha256=sha256(backbone),upstream=str(tmp_path),
        configs={},annotations={},source={},upstream_source={},stages=[],banks=[])
    rp=tmp_path/'receipt.json';rp.write_text(json.dumps(receipt))
    monkeypatch.setattr(ldmr_sequence,'verify_dependencies',lambda r:None)
    events=[]
    monkeypatch.setattr(head_surgery,'expand_checkpoint',lambda *a,**kw:events.append(('expand',a[2])))
    def configure(output,stage,receipt,previous,env,save):
        assert len(receipt['banks'])==stage-1
        events.append(('configure',stage))
        if failure=='context' and stage==2:raise ValueError('context failure')
        return output/f'stage{stage}.py'
    monkeypatch.setattr(sequence,'prepare_pseudo_stage',configure)
    def train(command,**kwargs):
        stage=int(Path(command[-3]).stem.removeprefix('stage'))
        events.append(('train',stage))
        if failure=='train' and stage==2:raise ValueError('training failure')
        e=exposure(stage,0 if stage==1 else 120)
        meta=dict(cdcil_protocol_id=PROTOCOL_ID,cdcil_stage=stage,cdcil_method='ldmr',
            cdcil_method_id=method_id('ldmr'),cdcil_replay_seats=e['replay_seats'],cdcil_exposure=e,
            epoch=stage_spec(stage)['epochs'],iter=e['optimizer_steps'])
        torch.save(dict(meta=meta,state_dict={'decoder.outs_cls.2.weight':torch.zeros(stage_spec(stage)['head_rows'],1)}),
            tmp_path/f'stage{stage}'/f"epoch_{stage_spec(stage)['epochs']}.pth")
    monkeypatch.setattr(sequence.subprocess,'run',train)
    def publish(output,stage,receipt,env,save):
        events.append(('bank',stage))
        assert receipt['stages'][-1]['stage']==stage
        if failure=='bank' and stage==2:raise ValueError('bank failure')
        receipt['banks'].append(dict(stage=stage));save()
    monkeypatch.setattr(ldmr_sequence,'publish_bank',publish)
    if failure:
        with pytest.raises(ValueError):sequence.execute(tmp_path)
        result=json.loads(rp.read_text());assert result['status']=='failed'
        assert not any(stage>2 for _,stage in events)
        assert len(result['banks'])==1
    else:
        sequence.execute(tmp_path)
        result=json.loads(rp.read_text());assert result['status']=='training_complete_evaluation_pending'
        assert len(result['banks'])==len(result['stages'])==6
        for stage in range(1,6):assert events.index(('bank',stage))<events.index(('configure',stage+1))


def test_preparation_preserves_virtualenv_entry_and_pins_bank_sources(tmp_path,monkeypatch):
    from ldmr_cdcil.contract import ORDER
    repo=tmp_path/'repo';reference=repo/'adapters/ldmr_cdcil/reference';reference.mkdir(parents=True)
    source=repo/'mmdet3d/selector.py';source.parent.mkdir();source.write_text('# original selector\n')
    monkeypatch.setattr(ldmr_sequence,'REFERENCE',reference)
    binary=tmp_path/'python-real';binary.write_bytes(b'fixture');binary.chmod(0o700)
    entry=tmp_path/'venv/bin/python';entry.parent.mkdir(parents=True);entry.symlink_to(binary)
    manifest={}
    for domain in ORDER:
        path=tmp_path/(domain+'.pkl');path.write_bytes(b'fixture')
        manifest[domain]=dict(train=str(path))
    exports=tmp_path/'exports.json';exports.write_text(json.dumps(manifest))
    receipt=ldmr_sequence.prepare_dependencies(exports,entry)
    assert receipt['legacy_python']==str(entry) and receipt['legacy_python']!=str(binary)
    ldmr_sequence.verify_dependencies(receipt)
    source.write_text('# changed selector\n')
    with pytest.raises(ValueError):ldmr_sequence.verify_dependencies(receipt)


@pytest.mark.parametrize('difference',[None,'weights','iteration','diagnostic','missing_final'])
def test_final_observation_matches_completed_student(tmp_path,difference):
    stage=2
    spec=stage_spec(stage)
    allocation=exposure(stage,120)
    meta=dict(cdcil_protocol_id=PROTOCOL_ID,cdcil_stage=stage,cdcil_method='ldmr',
        cdcil_method_id=method_id('ldmr'),cdcil_replay_seats=120,cdcil_exposure=allocation,
        epoch=spec['epochs'],iter=allocation['optimizer_steps'])
    trained=tmp_path/'student.pth'
    torch.save(dict(meta=meta,state_dict={'weight':torch.ones(2)}),trained)
    measured=tmp_path/f"epoch_{spec['epochs']}.pth"
    observed=dict(meta,cdcil_method='ldmr_observation',analysis_only=False)
    if difference=='iteration':observed['iter']-=1
    if difference=='diagnostic':observed['analysis_only']=True
    weights=torch.zeros(2) if difference=='weights' else torch.ones(2)
    torch.save(dict(meta=observed,state_dict={'weight':weights}),measured)
    checks={} if difference=='missing_final' else {str(measured):sha256(measured)}
    (tmp_path/'complete.json').write_text(json.dumps(dict(cdcil_protocol_id=PROTOCOL_ID,checkpoints=checks)))
    checkpoint=dict(checkpoint=str(trained),sha256=sha256(trained))
    if difference:
        with pytest.raises(ValueError):ldmr_sequence.verify_final_observation(tmp_path,stage,checkpoint)
    else:
        result=ldmr_sequence.verify_final_observation(tmp_path,stage,checkpoint)
        assert result['sha256']==sha256(measured)
        assert result['checkpoint_sha256']==sha256(trained)


@pytest.mark.parametrize('mutation',[None,'teacher','collection','observation','missing'])
def test_bank_boundary_rechecked_before_consumer(tmp_path,mutation):
    teacher=tmp_path/'student.pth';teacher.write_bytes(b'student')
    observed=tmp_path/'observed.pth';observed.write_bytes(b'observed')
    checkpoint=dict(stage=1,checkpoint=str(teacher),sha256=sha256(teacher))
    boundary=dict(path=str(observed),sha256=sha256(observed),collection_sha256='collection',
        checkpoint_sha256=checkpoint['sha256'])
    aligned=dict(collection_sha256='collection',evidence={str(observed):sha256(observed)})
    (tmp_path/'aligned.json').write_text(json.dumps(aligned))
    bank=dict(path=str(tmp_path),stage=1,final_observation=boundary)
    if mutation=='teacher':teacher.write_bytes(b'different teacher')
    elif mutation=='collection':boundary['collection_sha256']='other'
    elif mutation=='observation':boundary['sha256']='other'
    elif mutation=='missing':bank.pop('final_observation')
    if mutation:
        with pytest.raises(ValueError):ldmr_sequence.verify_bank_boundary(bank,[checkpoint])
    else:ldmr_sequence.verify_bank_boundary(bank,[checkpoint])

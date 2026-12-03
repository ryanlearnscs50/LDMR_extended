from copy import deepcopy
import random
import numpy as np
import pytest
import torch
from ldmr_cdcil.contract import ORDER,PROTOCOL_ID,stage_spec
from ldmr_cdcil.contexts import prediction_context,replay_context
from ldmr_cdcil.learning_dynamics import scoring_protocol
from ldmr_cdcil.tr3d_ld import validate_context,isolated_measurement
from ldmr_cdcil.tr3d_pseudo import READOUT
from ldmr_unidet3d.reviewing import review_boundaries


def context(stage=2):
    protocol=scoring_protocol();seats=[];geometry=[];datasets={}
    for saved,domain in enumerate(ORDER[:stage],1):
        path=f'/data/{domain}/scene.bin'
        seats.append(dict(scene_id=protocol.scene_key(domain,'scene.bin'),save_stage=saved,dataset=domain,
            lidar_path=path,boxes=[[0,0,0,1,1,1]],box_dim=6,labels=[protocol.local_to_global[domain][0]],
            target_context=replay_context(domain,saved,'native')))
        geometry.append(dict(lidar_path=path,lidar_points=dict(lidar_path=path)))
        datasets[domain]=dict(type='CDCILTR3DDataset',stage=saved,pipeline=[dict(type='Collect3D',keys=['points'])])
    return dict(version=2,detector='tr3d',cdcil_protocol_id=PROTOCOL_ID,protocol_id=protocol.identity,stage=stage,
        expected_steps=review_boundaries(stage_spec(stage)['epochs']),prediction_context=prediction_context(stage,list(ORDER[:stage])),
        seats=seats,geometry=geometry,datasets=datasets,readout=dict(READOUT),iou_thr=.25,q_metric='f1',eps=1e-9,diagnostic_scene_limit=1)


@pytest.mark.parametrize('stage',range(1,7))
def test_native_context(stage):
    c=context(stage);assert validate_context(c,stage,allow_diagnostic=True)==c
    with pytest.raises(ValueError,match='diagnostic'):validate_context(c,stage)
    from ldmr_cdcil.ld_context import validate_context as unidet
    with pytest.raises(ValueError,match='detector'):unidet(c,stage,allow_diagnostic=True)


@pytest.mark.parametrize('mutation',[
    lambda c:c.update(detector='unidet3d'),
    lambda c:c['geometry'][0].update(super_pts_path='unused'),
    lambda c:c['geometry'][0].update(ann_info={}),
    lambda c:c['datasets']['scannet'].update(test_mode=True),
    lambda c:c['datasets']['scannet'].update(pseudo_options={'path':'x'}),
    lambda c:c['datasets']['scannet']['pipeline'].append(dict(type='LoadAnnotations3D')),
    lambda c:c['datasets']['scannet']['pipeline'][0].update(keys=['points','gt_labels_3d']),
    lambda c:c['readout'].update(score_thr=.5),
    lambda c:c['datasets'].pop('scannet'),
    lambda c:c['seats'][0].update(labels=[999]),
])
def test_invalid_context(mutation):
    c=context();mutation(c)
    with pytest.raises(ValueError):validate_context(c,2,allow_diagnostic=True)


def test_isolation_even_on_failure():
    model=torch.nn.Sequential(torch.nn.Linear(2,2),torch.nn.Dropout());model.train();model[0].eval()
    modes=[m.training for m in model.modules()];rng=torch.get_rng_state();p=random.getstate();n=np.random.get_state()
    with pytest.raises(RuntimeError):
        with isolated_measurement(model):
            assert not model.training
            torch.rand(3);random.random();np.random.rand();raise RuntimeError('probe failed')
    assert modes==[m.training for m in model.modules()] and torch.equal(rng,torch.get_rng_state()) and p==random.getstate()
    assert np.array_equal(n[1],np.random.get_state()[1]) and n[2:]==np.random.get_state()[2:]


def test_short_hook_requires_explicit_diagnostic():
    from ldmr_cdcil.tr3d_ld_hooks import TR3DLDReviewHook
    with pytest.raises(ValueError,match='diagnostic only'):TR3DLDReviewHook('x','y',diagnostic_steps=[0,1])


@pytest.mark.parametrize('stage',range(1,7))
def test_ldmr_completed_teacher_requires_extra_exposure(stage):
    from ldmr_cdcil.tr3d_pseudo import validate_teacher,method_id
    from ldmr_cdcil.tr3d_transition import HEAD_W,HEAD_B
    from ldmr_cdcil.ldmr_method import exposure
    spec=stage_spec(stage);allocation=exposure(stage,0 if stage==1 else 120);n=len(spec['classes'])
    state=dict(state_dict={HEAD_W:torch.zeros(4,n),HEAD_B:torch.zeros(1,n)},meta=dict(
        cdcil_protocol_id=PROTOCOL_ID,cdcil_detector='tr3d',cdcil_stage=stage,cdcil_method='ldmr',
        cdcil_method_id=method_id('ldmr'),cdcil_replay_seats=allocation['replay_seats'],
        cdcil_exposure=allocation,epoch=spec['epochs'],iter=allocation['optimizer_steps']))
    validate_teacher(state,stage,'ldmr')
    wrong=deepcopy(state);wrong['meta']['cdcil_detector']='unidet3d'
    with pytest.raises(ValueError):validate_teacher(wrong,stage,'ldmr')
    if stage>1:
        wrong=deepcopy(state);wrong['meta']['iter']=spec['optimizer_steps']
        with pytest.raises(ValueError,match='exposure'):validate_teacher(wrong,stage,'ldmr')
    wrong=deepcopy(state);wrong['meta']['analysis_only']=True
    with pytest.raises(ValueError):validate_teacher(wrong,stage,'ldmr')


def test_six_stage_ldmr_driver_boundaries(tmp_path,monkeypatch):
    import json
    from pathlib import Path
    from types import SimpleNamespace
    from mmcv import Config
    from ldmr_tr3d.config_io import write_resolved_config
    from ldmr_cdcil.preflight import sha256
    from ldmr_cdcil.tr3d_pseudo import method_id
    from ldmr_cdcil.tr3d_transition import HEAD_W,HEAD_B
    from ldmr_cdcil.ldmr_method import exposure
    import ldmr_cdcil.tr3d_sequence as seq
    import ldmr_cdcil.tr3d_ld as ld
    import ldmr_cdcil.tr3d_ldmr_configuration as config
    import ldmr_cdcil.bank as bank_module
    configs=[];inputs={};calls=[]
    base=tmp_path/'base.py';base.write_text('model = {}\n')
    exports=tmp_path/'exports.json';exports.write_text('{}')
    for stage in range(1,7):
        p=tmp_path/f'base{stage}.py'
        write_resolved_config(Config(dict(cdcil=dict(stage=stage,method='fine_tuning'),
            load_from=str(tmp_path/f'stage{stage}/init.pth') if stage>1 else None)),p)
        configs.append(str(p));inputs[str(p)]=sha256(p)
    receipt=tmp_path/'receipt.json'
    receipt.write_text(json.dumps(dict(status='prepared',stages=[],pseudo=[],banks=[],ld_contexts=[],inputs=inputs,
        configs=configs,output=str(tmp_path),method='ldmr',base=str(base),exports=str(exports),upstream='unused',seed=0)))
    def prepare(base,exports,upstream,stage,seats,output,**kwargs):
        calls.append(('context',stage));output.mkdir();p=output/'context.json';p.write_text('{}')
        return dict(path=str(p),sha256=sha256(p))
    monkeypatch.setattr(ld,'prepare',prepare)
    def configure(cfg,*args,artifact_options,bank):
        stage=cfg['cdcil']['stage'];assert bool(bank)==bool(artifact_options)==(stage>1)
        if artifact_options:assert artifact_options['teacher_method']=='ldmr'
        cfg['cdcil']['method']='ldmr';return cfg
    monkeypatch.setattr(config,'configure',configure)
    def seats(directory,stage,digest,**kwargs):
        assert kwargs['detector']=='tr3d'
        return [dict(lidar_path='fixture',context={})]
    monkeypatch.setattr(bank_module,'replay_seats',seats)
    def publish(stage,exports,collection,digest,output,**kwargs):
        assert kwargs['detector']=='tr3d';calls.append(('bank',stage));output.mkdir()
        complete=json.loads((collection/'complete.json').read_text())
        p=output/'aligned.json';p.write_text(json.dumps(dict(collection_sha256=digest,evidence=complete['checkpoints'])))
        return dict(path=str(output),sha256=sha256(p))
    monkeypatch.setattr(bank_module,'publish',publish)
    def run(command,**kwargs):
        if 'ldmr_cdcil.tr3d_collect_pseudo' in command:
            stage=int(command[command.index('--stage')+1]);calls.append(('teacher',stage))
            assert command[command.index('--teacher-method')+1]=='ldmr'
            out=Path(command[command.index('--output')+1]);out.mkdir();artifact=out/'pseudo.json';artifact.write_text('{}')
            (out/'receipt.json').write_text(json.dumps(dict(analysis_only=False,artifact=str(artifact),artifact_sha256=sha256(artifact))))
        else:
            cfg=Config.fromfile(command[command.index('--config')+1]);stage=cfg.cdcil.stage;spec=stage_spec(stage)
            calls.append(('train',stage));allocation=exposure(stage,0 if stage==1 else 120)
            if stage>1:
                init=torch.load(cfg.load_from,map_location='cpu');assert 'optimizer' not in init and init['meta']['initialization_only'];state=init['state_dict']
            else:state={HEAD_W:torch.ones(4,len(spec['classes'])),HEAD_B:torch.ones(1,len(spec['classes']))}
            meta=dict(cdcil_detector='tr3d',cdcil_protocol_id=PROTOCOL_ID,cdcil_stage=stage,cdcil_method='ldmr',
                cdcil_method_id=method_id('ldmr'),epoch=spec['epochs'],iter=allocation['optimizer_steps'],
                cdcil_replay_seats=allocation['replay_seats'],cdcil_exposure=allocation)
            p=tmp_path/f'stage{stage}/complete.pth';torch.save(dict(state_dict=state,meta=meta),p)
            (p.parent/'completion.json').write_text(json.dumps(dict(stage=stage,checkpoint=str(p),sha256=sha256(p),analysis_only=False)))
            collection=p.parent/'aligned_ld';collection.mkdir();observation=collection/f"epoch_{spec['epochs']}.pth"
            torch.save(dict(state_dict=state,meta=dict(meta,cdcil_method='ldmr_observation')),observation)
            (collection/'complete.json').write_text(json.dumps(dict(cdcil_protocol_id=PROTOCOL_ID,checkpoints={str(observation):sha256(observation)})))
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(seq.subprocess,'run',run)
    result=seq.execute(receipt)
    assert result['status']=='training_complete_evaluation_pending'
    assert len(result['stages'])==len(result['banks'])==len(result['ld_contexts'])==6
    assert calls==[item for stage in range(1,7) for item in
        ([('teacher',stage)] if stage>1 else [])+[('context',stage),('train',stage),('bank',stage)]]


def test_empty_targets_keep_both_prediction_graphs():
    from types import SimpleNamespace
    from mmdet3d.models.dense_heads.tr3d_head import TR3DHead
    cls=torch.randn(5,3,requires_grad=True);bbox=torch.randn(5,8,requires_grad=True);points=torch.randn(5,3)
    dummy=SimpleNamespace(enable_assigner_diagnostics=False,
        assigner=SimpleNamespace(assign=lambda *args:torch.full((5,),-1,dtype=torch.long)),
        _accumulate_classwise_cls_loss=lambda **kwargs:None)
    box_loss,cls_loss,mask=TR3DHead._loss_single(dummy,[bbox],[cls],[points],None,torch.empty(0,dtype=torch.long),{})
    loss=box_loss.sum()+cls_loss.sum();assert loss.item()==0
    loss.backward()
    assert bbox.grad is not None and cls.grad is not None
    assert torch.equal(bbox.grad,torch.zeros_like(bbox)) and torch.equal(cls.grad,torch.zeros_like(cls))

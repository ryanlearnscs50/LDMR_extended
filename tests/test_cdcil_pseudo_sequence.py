"""Real configuration/artifact/head transitions with controlled subprocesses."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace as NS
import pytest
import torch
from mmengine import Config
from ldmr_cdcil.contract import ORDER, PROTOCOL_ID, stage_spec
from ldmr_cdcil.methods import method_id, validate_completed
from ldmr_cdcil.configuration import training_config
from ldmr_cdcil.preflight import sha256
from ldmr_cdcil import sequence


def metadata(stage, method='pseudo'):
    spec=stage_spec(stage)
    return dict(cdcil_protocol_id=PROTOCOL_ID,cdcil_stage=stage,cdcil_method=method,
                cdcil_method_id=method_id(method),epoch=spec['epochs'],iter=spec['optimizer_steps'])


@pytest.mark.parametrize('stage',range(1,7))
def test_pseudo_checkpoint_identity_and_exposure(stage):
    good=metadata(stage);validate_completed(good,stage,'pseudo')
    for changes in ({'cdcil_method':'fine_tuning'},{'cdcil_method_id':'old'},
                    {'analysis_only':True},{'iter':1},{'cdcil_protocol_id':'historical'}):
        with pytest.raises(ValueError):validate_completed(dict(good,**changes),stage,'pseudo')
    with pytest.raises(ValueError):validate_completed(good,stage,'fine_tuning')


def test_hook_records_pseudo_not_ft():
    from ldmr_cdcil.hooks import PseudoCDCILCheckpointHook
    checkpoint={}
    PseudoCDCILCheckpointHook(3).before_save_checkpoint(None,checkpoint)
    assert checkpoint['meta']['cdcil_method']=='pseudo'
    assert checkpoint['meta']['cdcil_method_id']==method_id('pseudo')
    assert checkpoint['meta']['cdcil_extra_memory']=='none'


@pytest.mark.parametrize('failure',[None,'collection_failed','diagnostic_collection','wrong_teacher','ft_checkpoint'])
def test_pseudo_six_stage_orchestration(tmp_path,monkeypatch,failure):
    from ldmr_cdcil import pseudo_configuration
    from ldmr_cdcil.pseudo_artifact import write
    roots={name:str(tmp_path/name) for name in ORDER}
    backbone=tmp_path/'backbone';backbone.write_bytes(b'fixture')
    monkeypatch.setattr(sequence,'REFERENCE_BACKBONE_SHA256',sha256(backbone))
    root_manifest=tmp_path/'roots.json';root_manifest.write_text(json.dumps(roots))
    configs={}
    for stage in range(1,7):
        work=tmp_path/f'stage{stage}'
        cfg=training_config(stage,roots,work,backbone,previous=work/'init_from_prev.pth' if stage>1 else None,workers=0)
        path=tmp_path/f'stage{stage}.py';cfg.dump(str(path));configs[str(path)]=sha256(path)
    receipt=dict(method='pseudo',method_id=method_id('pseudo'),status='prepared_not_trained',
        backbone=str(backbone),backbone_sha256=sha256(backbone),upstream=str(tmp_path),
        root_manifest=str(root_manifest),root_manifest_sha256=sha256(root_manifest),seed=0,
        configs=configs,annotations={},upstream_source={},source={},stages=[])
    rp=tmp_path/'receipt.json';rp.write_text(json.dumps(receipt))
    points={};events=[]
    monkeypatch.setattr(pseudo_configuration,'current_training_points',lambda cfg:points[cfg.cdcil.stage])
    def process(command,**kwargs):
        if 'ldmr_cdcil.collect_pseudo' in command:
            stage=int(command[command.index('--stage')+1]);events.append(('collect',stage))
            assert '--analysis-scene-limit' not in command
            assert command[command.index('--teacher-method')+1]=='pseudo'
            assert kwargs['env']['CUDA_VISIBLE_DEVICES']=='0'
            if failure=='collection_failed':raise RuntimeError('collection failed')
            checkpoint=Path(command[command.index('--checkpoint')+1])
            assert checkpoint==tmp_path/f'stage{stage-1}'/f"epoch_{stage_spec(stage-1)['epochs']}.pth"
            validate_completed(torch.load(checkpoint)['meta'],stage-1,'pseudo')
            directory=Path(command[command.index('--output')+1]);directory.mkdir()
            domain=tmp_path/stage_spec(stage)['dataset'];domain.mkdir(exist_ok=True)
            points[stage]=[]
            for i in range(stage_spec(stage)['train_scenes']):
                p=domain/f'{i}.bin';p.write_bytes(b'points');points[stage].append(str(p))
            asset=directory/'metadata';asset.write_bytes(b'fixture')
            artifact=directory/'pseudo.json'
            digest=write(artifact,stage,{p:dict(boxes=[],labels=[],scores=[]) for p in points[stage]},points[stage],
                         checkpoint,asset,[asset],[asset],[asset],teacher_method='pseudo')
            report=dict(status='complete',analysis_only=False,stage=stage,teacher_method='pseudo',
                teacher_method_id=method_id('pseudo'),teacher_sha256=sha256(checkpoint),
                full_training_scenes=len(points[stage]),collected_scenes=len(points[stage]),
                artifact=str(artifact),artifact_sha256=digest)
            if failure=='diagnostic_collection':report['analysis_only']=True
            if failure=='wrong_teacher':report['teacher_sha256']='wrong'
            (directory/'receipt.json').write_text(json.dumps(report))
        else:
            stage=1+sum(e[0]=='train' for e in events);events.append(('train',stage))
            cfg=Config.fromfile(command[-3])
            assert cfg.cdcil.method=='pseudo' and cfg.cdcil.method_id==method_id('pseudo')
            assert cfg.train_cfg.max_epochs==stage_spec(stage)['epochs']
            assert cfg.train_dataloader.batch_size==4
            assert cfg.custom_hooks[-1].type=='PseudoCDCILCheckpointHook'
            assert cfg.model.criterion.matcher.type=='UniMatcher'
            if stage>1:
                init=torch.load(cfg.load_from)
                assert 'optimizer' not in init
                assert init['state_dict']['decoder.outs_cls.2.weight'].shape[0]==stage_spec(stage)['head_rows']
                kinds=[s['type'] for e in cfg.train_dataloader.dataset.datasets for s in e.pipeline]
                assert ('CDCILLoadMaskPseudo' if stage==3 else 'CDCILMergePseudoBoxes') in kinds
                assert (cfg.model.type=='CDCILMaskPseudoUniDet3D')==(stage==3)
            meta=metadata(stage,'fine_tuning' if failure=='ft_checkpoint' and stage==2 else 'pseudo')
            torch.save(dict(meta=meta,state_dict={
                'decoder.outs_cls.2.weight':torch.ones(stage_spec(stage)['head_rows'],4),
                'decoder.outs_cls.2.bias':torch.ones(stage_spec(stage)['head_rows'])}),
                tmp_path/f'stage{stage}'/f"epoch_{stage_spec(stage)['epochs']}.pth")
    monkeypatch.setattr(sequence.subprocess,'run',process)
    if failure:
        with pytest.raises((ValueError,RuntimeError)):sequence.execute(tmp_path)
        assert json.loads(rp.read_text())['status']=='failed'
        assert ('train',3) not in events
        if failure!='ft_checkpoint':assert ('train',2) not in events
    else:
        sequence.execute(tmp_path)
        final=json.loads(rp.read_text())
        assert final['status']=='training_complete_evaluation_pending'
        assert len(final['stages'])==6 and len(final['pseudo_artifacts'])==5
        assert events==[('train',1)]+[e for s in range(2,7) for e in [('collect',s),('train',s)]]
        sequence.verify_inputs(final)
        Path(final['pseudo_artifacts'][0]['path']).write_text('changed')
        with pytest.raises(ValueError,match='pseudo artifact changed'):sequence.verify_inputs(final)


def test_pending_templates_refused_and_finalized_config_preserves_recipe(tmp_path):
    from ldmr_cdcil.pseudo_configuration import configure
    from ldmr_cdcil.hooks import ReferenceCDCILCheckpointHook
    roots={n:str(tmp_path/n) for n in ORDER}
    cfg=training_config(1,roots,tmp_path/'work',tmp_path/'backbone')
    cfg.cdcil.pending_method='pseudo'
    runner=NS(cfg=cfg)
    with pytest.raises(ValueError,match='template'):
        ReferenceCDCILCheckpointHook(1).before_train(runner)
    final=configure(cfg)
    assert final.cdcil.method=='pseudo' and 'pending_method' not in final.cdcil
    assert cfg.cdcil.pending_method=='pseudo'
    for name in ('model','train_dataloader','train_cfg','optim_wrapper','param_scheduler'):
        assert final[name]==cfg[name]
    with pytest.raises(ValueError,match='artifact'):
        configure(training_config(2,roots,tmp_path/'work',tmp_path/'backbone',previous=tmp_path/'init'))


def test_evaluation_accepts_only_requested_method(tmp_path,monkeypatch):
    from ldmr_cdcil import evaluation
    from incremental import eval_stage
    ckpt=tmp_path/'final.pth';torch.save(dict(meta=metadata(6)),ckpt)
    class Cfg:
        def dump(self,path):Path(path).write_text('# test')
    monkeypatch.setattr(evaluation,'evaluation_config',lambda *args:Cfg())
    block={'pooled/n_scenes':1068,'pooled/n_classes_total':99,'pooled/n_classes_scored':96,
           'pooled/mAP_0.25':.2,'pooled/mAP_0.50':.1}
    for domain in ORDER:
        block.update({domain+'/mAP_0.25':.2, domain+'/mAP_0.50':.1})
    calls=[]
    def score(*args,**kwargs):
        calls.append(1);return [dict(block),dict(block)]
    monkeypatch.setattr(eval_stage,'run_eval',score)
    result=evaluation.evaluate({},ckpt,tmp_path/'eval',method='pseudo')
    assert result['method']=='pseudo' and result['method_id']==method_id('pseudo')
    with pytest.raises(ValueError):evaluation.evaluate({},ckpt,tmp_path/'wrong',method='fine_tuning')
    assert len(calls)==1


@pytest.fixture(autouse=True)
def fixture_config_serialization_without_cosmetic_formatting(monkeypatch):
    # Exercise real config serialization without YAPF's costly layout search.
    original = Config.dump
    def dump(config, *args, **kwargs):
        object.__setattr__(config, '_format_python_code', False)
        return original(config, *args, **kwargs)
    monkeypatch.setattr(Config, 'dump', dump)

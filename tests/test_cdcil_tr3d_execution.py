import json
from pathlib import Path
from types import SimpleNamespace
import pytest
from ldmr_cdcil.tr3d_sequence import execute
from ldmr_cdcil.tr3d_replay import TR3DExtraReplaySampler
from ldmr_cdcil.contract import stage_spec
from ldmr_cdcil.ldmr_method import exposure


def test_sequence_rejects_reexecution_and_changed_inputs(tmp_path):
    p=tmp_path/'receipt.json'
    p.write_text(json.dumps(dict(status='failed',stages=[])))
    with pytest.raises(ValueError,match='fresh'):execute(p)
    source=tmp_path/'source.py';source.write_text('changed')
    p.write_text(json.dumps(dict(status='prepared',stages=[],inputs={str(source):'wrong'})))
    with pytest.raises(ValueError):execute(p)
    assert json.loads(p.read_text())['status']=='prepared'


class Data:
    def __init__(self,stage,seats):
        self.stage=stage;self.current_size=stage_spec(stage)['samples_per_epoch']
        self.replay_ids=[str(i) for i in range(seats)]
    def __len__(self):return self.current_size+len(self.replay_ids)


@pytest.mark.parametrize('stage',range(2,7))
@pytest.mark.parametrize('seats',[3,120])
def test_replay_preserves_reference_shards_and_covers_memory(stage,seats):
    ds=Data(stage,seats);samplers=[TR3DExtraReplaySampler(ds,r) for r in (0,1)]
    n=exposure(stage,seats)['replay_padded_draws']//2
    shards=[list(s) for s in samplers]
    assert n%4==0
    for s,indices in zip(samplers,shards):
        assert indices[n:]==list(s.current)
        assert (len(indices)+3)//4==exposure(stage,seats)['steps_per_epoch']
    assert set(shards[0][:n]+shards[1][:n])==set(range(ds.current_size,len(ds)))
    for s in samplers:
        s.update_review({i:100 if i=='0' else 1 for i in ds.replay_ids},0)
        first=list(s);s.set_epoch(1);second=list(s)
        assert first!=second
        with pytest.raises(ValueError):s.update_review({i:1 for i in ds.replay_ids},0)
        with pytest.raises(ValueError):s.update_review({'bad':1},1)


@pytest.mark.parametrize('shared', [False, True])
def test_six_stage_driver_connects_own_teachers_and_fresh_initializations(tmp_path,monkeypatch,shared):
    import torch
    from mmcv import Config
    from ldmr_tr3d.config_io import write_resolved_config
    from ldmr_cdcil.contract import PROTOCOL_ID
    from ldmr_cdcil.preflight import sha256
    from ldmr_cdcil.tr3d_pseudo import method_id
    from ldmr_cdcil.tr3d_transition import HEAD_W,HEAD_B
    import ldmr_cdcil.tr3d_pseudo_configuration as pc
    import ldmr_cdcil.tr3d_sequence as seq
    configs=[];inputs={}
    for stage in range(1,7):
        p=tmp_path/f'base{stage}.py'
        write_resolved_config(Config(dict(cdcil=dict(stage=stage,method='fine_tuning'),
            load_from=str(tmp_path/f'stage{stage}/init.pth') if stage>1 else None)),p)
        configs.append(str(p));inputs[str(p)]=sha256(p)
    receipt=tmp_path/'receipt.json'
    receipt.write_text(json.dumps(dict(status='prepared',stages=[],pseudo=[],inputs=inputs,
        configs=configs,output=str(tmp_path),method='pseudo',base='unused',exports='unused',upstream='unused',seed=0)))
    if shared:
        from ldmr_cdcil import shared_stage1
        donor=tmp_path/'donor.pth';spec=stage_spec(1)
        torch.save(dict(state_dict={HEAD_W:torch.ones(4,len(spec['classes'])),HEAD_B:torch.ones(1,len(spec['classes']))},
            meta=dict(cdcil_detector='tr3d',cdcil_protocol_id=PROTOCOL_ID,cdcil_stage=1,
                cdcil_method='pseudo',cdcil_method_id=method_id('pseudo'),epoch=spec['epochs'],iter=spec['optimizer_steps'])),donor)
        r=json.loads(receipt.read_text());r['shared_stage1']={'fixture':True};receipt.write_text(json.dumps(r))
        monkeypatch.setattr(shared_stage1,'adopt',lambda r,o:dict(stage=1,checkpoint=str(donor),sha256=sha256(donor)))
    configured=[];calls=[]
    def configure(cfg,options):
        stage=cfg['cdcil']['stage'];assert cfg['cdcil']['method']=='fine_tuning'
        assert bool(options)==(stage>1)
        if options:assert options['teacher_method']=='pseudo'
        cfg['cdcil']['method']='pseudo';configured.append(stage);return cfg
    monkeypatch.setattr(pc,'configure',configure)
    def run(command,**kwargs):
        if 'ldmr_cdcil.tr3d_collect_pseudo' in command:
            stage=int(command[command.index('--stage')+1]);calls.append(('teacher',stage))
            assert command[command.index('--teacher-method')+1]=='pseudo'
            output=Path(command[command.index('--output')+1]);output.mkdir()
            artifact=output/'pseudo.json';artifact.write_text('{}')
            (output/'receipt.json').write_text(json.dumps(dict(analysis_only=False,
                artifact=str(artifact),artifact_sha256=sha256(artifact))))
        else:
            cfg=Config.fromfile(command[command.index('--config')+1]);stage=cfg.cdcil.stage
            calls.append(('train',stage));spec=stage_spec(stage)
            if stage>1:
                init=torch.load(cfg.load_from,map_location='cpu')
                assert 'optimizer' not in init and init['meta']['initialization_only']
                state=init['state_dict']
            else:state={HEAD_W:torch.ones(4,len(spec['classes'])),HEAD_B:torch.ones(1,len(spec['classes']))}
            p=tmp_path/f'stage{stage}/complete.pth'
            torch.save(dict(state_dict=state,meta=dict(cdcil_detector='tr3d',cdcil_protocol_id=PROTOCOL_ID,
                cdcil_stage=stage,cdcil_method='pseudo',cdcil_method_id=method_id('pseudo'),
                epoch=spec['epochs'],iter=spec['optimizer_steps'])),p)
            (p.parent/'completion.json').write_text(json.dumps(dict(stage=stage,checkpoint=str(p),sha256=sha256(p),analysis_only=False)))
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(seq.subprocess,'run',run)
    result=execute(receipt)
    assert result['status']=='training_complete_evaluation_pending'
    assert configured==list(range(2 if shared else 1,7))
    assert calls==([] if shared else [('train',1)])+[item for s in range(2,7) for item in [('teacher',s),('train',s)]]
    if shared:assert not (tmp_path/'stage1').exists()
    assert len(result['stages'])==6 and len(result['pseudo'])==5

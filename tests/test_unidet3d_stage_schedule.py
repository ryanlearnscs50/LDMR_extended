"""Schedule propagation tests; fake subprocesses never train or produce scores."""
from argparse import Namespace
import importlib.util
import json
from pathlib import Path
import pickle
import sys
import pytest

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO/'adapters'))
from ldmr_unidet3d.stage_schedule import original_sun_passes,stage_epochs,stage_ld_epochs
from ldmr_unidet3d.recipes import apply_reference_recipe
from ldmr_unidet3d.reviewing import review_boundaries

def options(setting='sunrgbd40_s5_freqorder'):
    return Namespace(recipe='ldmr',memory_mode='scene',stage_setting=setting,epochs=12,
                     ld_epochs=None,reviewing=False,pseudo=False,batch_size=8,validation_interval=15)

def test_named_sun_uses_original_exposure_and_scannet_is_unchanged():
    args=options();apply_reference_recipe(args)
    assert args.stage_epochs==[75,30,30,15,15] and args.epochs==75
    assert args.nominal_stage_epochs==[5,2,2,1,1]
    for stage,n in enumerate(args.stage_epochs,1):
        assert stage_epochs(vars(args),stage)==n
        assert stage_ld_epochs(vars(args),stage)==list(range(0,n+1,n//5))
    old=options('scannet35_s5_freqorder');apply_reference_recipe(old)
    assert old.epochs==180 and not hasattr(old,'stage_epochs')
    assert original_sun_passes('sunrgbd40_s3_20_10_10_freqorder')==[75,30,30]

@pytest.mark.parametrize('bad',[[75,30],[75,30,30,15,0],[180,30,30,15,15],[True,30,30,15,15]])
def test_invalid_per_stage_schedule_rejected(bad):
    args=dict(stage_setting='sunrgbd40_s5_freqorder',epochs=75,stage_epochs=bad)
    with pytest.raises(ValueError):stage_epochs(args,1)

@pytest.mark.parametrize('mode,setting', [
    ('scene', 'sunrgbd40_s5_freqorder'),
    ('object', 'sunrgbd40_s5_freqorder'),
    ('object', 'sunrgbd40_s3_20_10_10_freqorder'),
    ('object', 'scannet35_s5_freqorder'),
    ('object', 'scannet35_s3_freqorder_15_10_10'),
])
def test_exact_sequence_routes_each_stage_schedule_and_teacher(tmp_path,monkeypatch,mode,setting):
    from ldmr_unidet3d import sequence,data,processes
    from ldmr_unidet3d.protocol import class_protocol
    protocol=class_protocol(setting)
    epochs = original_sun_passes(setting) if setting.startswith('sun') else [180] * len(protocol.stages)
    for split in ('train','val'):
        rows=[dict(sample_idx=split,ldmr_protocol_id=protocol.identity,
                   instances=[dict(bbox_label_3d=i) for i in range(len(protocol.names))])]
        (tmp_path/(split+'.pkl')).write_bytes(pickle.dumps(dict(data_list=rows)))
    monkeypatch.setattr(data,'verify_point_files',lambda row:None)
    monkeypatch.setattr(data,'validate_disjoint_splits',lambda *a:None)
    monkeypatch.setattr(sequence,'input_hashes',lambda *a:{'fixture':'hash'})
    monkeypatch.setattr(sequence,'sha256',lambda p:'fixture-source-hash')
    monkeypatch.setattr(sequence,'verify_hashes',lambda *a:None)
    commands=[];sealed=[]
    def fake_run(command,**kw):
        commands.append(command);kw['on_started'](123)
        if command[1].endswith('/train_stage.py'):
            folder=Path(command[command.index('--work-dir')+1]);folder.mkdir()
            epoch=command[command.index('--epochs')+1]
            (folder/f'epoch_{epoch}.pth').write_bytes(b'fixture')
        return 0
    def fake_seal(folder,stage,epochs,mode,total,pseudo,ld,reviewing):
        sealed.append((stage,epochs,ld));return {'fixture':'hash'}
    monkeypatch.setattr(processes,'run_managed',fake_run)
    monkeypatch.setattr(sequence,'seal_stage',fake_seal)
    tool=REPO/'adapters/tools/run_sequence.py'
    spec=importlib.util.spec_from_file_location('schedule_sequence_test',tool)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    argv=[str(tool),'--host-python',sys.executable,'--ldmr-python',sys.executable,
          '--upstream-root',str(tmp_path),'--train-info',str(tmp_path/'train.pkl'),
          '--val-info',str(tmp_path/'val.pkl'),'--work-dir',str(tmp_path/'output'),
          '--memory-mode',mode,'--recipe','ldmr' if mode=='scene' else 'tr3d_obj','--stage-setting',setting]
    monkeypatch.setattr(sys,'argv',argv);module.main()
    training=[c for c in commands if c[1].endswith('/train_stage.py')]
    teachers=[c for c in commands if c[1].endswith('/generate_pseudo.py')]
    assert [int(c[c.index('--epochs')+1]) for c in training] == epochs
    assert [Path(c[c.index('--checkpoint')+1]).name for c in teachers] == [
        f'epoch_{n}.pth' for n in epochs[:-1]]
    assert [row[1] for row in sealed] == epochs
    if mode == 'scene':
        for stage,n,ld in sealed:
            assert ld == review_boundaries(n,setting)
    else:
        exporters = [c for c in commands if c[1].endswith('/export_memory.py')]
        assert len(exporters) == len(training) == len(protocol.stages)
        assert '--crop-path' not in training[0]
        for i, (train, export) in enumerate(zip(training[1:], exporters[1:]), 1):
            previous = tmp_path / 'output' / f'stage_{i}' / 'bank'
            assert Path(train[train.index('--crop-path')+1]) == previous/'crops.pkl'
            assert Path(export[export.index('--previous-bank')+1]) == previous/'bank.pkl'
            assert Path(export[export.index('--previous-crops')+1]) == previous/'crops.pkl'
            assert export[export.index('--object-selector')+1] == 'tr3d_obj_replace'
            assert '--ld-epochs' not in train
    state=json.loads((tmp_path/'output/status.json').read_text())
    assert state['status']=='complete' and state['completed_stages']==list(range(1, len(epochs)+1))


def test_corrected_sun_receipt_requires_each_stage_final_epoch(tmp_path):
    from ldmr_unidet3d.protocol import class_protocol
    from ldmr_unidet3d.sequence import sha256,stage_operations
    from ldmr_unidet3d.class_results import describe,validate_result
    protocol=class_protocol('sunrgbd40_s5_freqorder');schedule=[75,30,30,15,15]
    args=dict(stage_setting=protocol.stage_setting,last_stage=None,epochs=75,stage_epochs=schedule,
              validation_interval=15,target_mode='boxes',batch_size=8,seed=201,memory_mode='scene',
              recipe='ldmr',pseudo=True,reviewing=True,scene_budget=528,ld_epochs=review_boundaries(75,protocol.stage_setting))
    for split,count in [('train',5285),('val',5050)]:
        rows=[dict(sample_idx=f'{split}{i}',ldmr_protocol_id=protocol.identity,instances=[dict(bbox_label_3d=i%40)]) for i in range(count)]
        p=tmp_path/(split+'.pkl');p.write_bytes(pickle.dumps(dict(metainfo=dict(classes=protocol.names,ldmr_protocol_id=protocol.identity),data_list=rows)));args[split+'_info']=str(p)
    state=dict(status='complete',completed_stages=list(range(1,6)),protocol_id=protocol.identity,memory_mode='scene',commands=[dict(label=f's{s}_{op}',returncode=0) for s in range(1,6) for op in stage_operations(s,'scene',True)])
    common=dict(run=str(tmp_path),protocol_id=protocol.identity,memory_mode='scene')
    weights=dict(common,input_files_verified=True,source_files_match_now=True,changed_or_missing_sources=[],stages=[dict(stage=s,epoch=n,finite_model_and_optimizer=True,learned_weight_transfer_exact=True,loaded_initialization_verified=True) for s,n in enumerate(schedule,1)])
    log=tmp_path/'log';log.write_text('synthetic contract fixture')
    metrics=dict(common,stages=[],evidence_sha256={str(log):sha256(log)})
    for stage,n in enumerate(schedule,1):
        values={name+'_AP_'+t:.25 for name in protocol.decoder_classes(stage) for t in ('0.25','0.50')};values.update({'mAP_0.25':.25,'mAP_0.50':.25})
        metrics['stages'].append(dict(stage=stage,validations=[dict(epoch=e,validation_scenes=5050,metrics=values) for e in range(15,n+1,15)]))
    for name,value in [('arguments',args),('status',state),('weights',weights),('metrics',metrics),('source_hashes',{}),('input_hashes',{})]:
        (tmp_path/(name+'.json')).write_text(json.dumps(value))
    result=describe(tmp_path,tmp_path/'weights.json',tmp_path/'metrics.json')
    assert result['stage_epochs']==schedule and result['epochs']==75
    paths=[tmp_path/(n+'.json') for n in ('arguments','status','weights','metrics','source_hashes','input_hashes')]+[tmp_path/'train.pkl',tmp_path/'val.pkl',log]
    result['evidence_sha256']={str(p):sha256(p) for p in paths}
    assert validate_result(result)['final_metrics']['mAP_0.25']==.25
    weights['stages'][1]['epoch']=180;(tmp_path/'weights.json').write_text(json.dumps(weights))
    with pytest.raises(ValueError,match='complete finite'):describe(tmp_path,tmp_path/'weights.json',tmp_path/'metrics.json')

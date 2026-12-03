"""CPU orchestration fixtures; these tests make no detector accuracy claim."""
import json
from pathlib import Path
import subprocess
import sys

import pytest
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'adapters'))
from ldmr_unidet3d.dataset_protocol import DATASET_ORDER,DatasetIncrementalProtocol
from ldmr_unidet3d.sequence import sha256
from ldmr_tr3d.dataset_sequence import sequence_plan,run_sequence


def setup(tmp_path,method='pseudo'):
    p=DatasetIncrementalProtocol({d:['chair',d] for d in DATASET_ORDER})
    source=tmp_path/'source.py';source.write_text('# fixture source')
    data=tmp_path/'points.bin';data.write_bytes(b'fixture geometry identity')
    sources={str(source):sha256(source)};inputs={str(data):sha256(data)}
    settings=dict(work_dir=str(tmp_path/'run'),python=sys.executable,exports_json=str(tmp_path/'exports.json'),
        method=method,epochs=1,repeats=1,batch_size=1,workers=0,seed=200,diagnostic_scene_limit=2,
        scene_counts={split:{d:2 for d in DATASET_ORDER} for split in ('train','val')})
    settings['train_scene_paths']={d:list(inputs) for d in DATASET_ORDER}
    settings['validation_annotations']=inputs
    return p,settings,sources,inputs


def executor(p,settings,sources,inputs,calls,fault=None):
    work=Path(settings['work_dir'])
    def execute(entry):
        calls.append((entry['kind'],entry.get('stage')))
        stage=entry.get('stage');kind=entry['kind']
        if fault=='teacher_exit' and kind=='teacher' and stage==2:return 17
        if kind=='training':
            directory=work/f'stage_{stage}_{DATASET_ORDER[stage-1]}';directory.mkdir()
            (directory/'resolved_stage.py').write_text(f'# fixture config stage {stage}')
            meta=dict(dataset_incremental_protocol_id=p.identity,dataset_incremental_stage=stage,
                dataset_incremental_method=settings['method'],epoch=1,dataset_incremental_diagnostic_scene_limit=2)
            model={'head.weight':torch.full((len(p.global_classes),),float(stage))}
            if fault=='nan_optimizer' and stage==2:optimizer={'rate':float('nan')}
            else:optimizer={'state':torch.tensor([float(stage)])}
            if fault=='partial_checkpoint' and stage==2:return 0
            torch.save(dict(meta=meta,state_dict=model,optimizer=optimizer),directory/'epoch_1.pth')
            if stage>1:
                previous=work/f'stage_{stage-1}_{DATASET_ORDER[stage-2]}'/'epoch_1.pth'
                receipt=dict(loaded_state_exact=True,stage=stage,protocol_id=p.identity,
                    checkpoint_sha256=sha256(previous),matched_tensors=1)
                if fault=='wrong_transfer' and stage==2:receipt['checkpoint_sha256']='0'*64
                (directory/'loaded_initialization.json').write_text(json.dumps(receipt))
        elif kind=='teacher':
            from ldmr_unidet3d.dataset_pseudo import dataset_pseudo_policy
            previous=work/f'stage_{stage-1}_{DATASET_ORDER[stage-2]}'
            predictions={path:dict(boxes=[],labels=[],scores=[]) for path in inputs}
            value=dict(version=1,protocol_id=p.identity,stage=stage,teacher_stage=stage-1,
                teacher_backbone='TR3D',teacher_input_fields=['points'],
                teacher_sha256=sha256(previous/'epoch_1.pth'),teacher_config_sha256=sha256(previous/'resolved_stage.py'),
                global_classes=list(p.global_classes),eligible_global_ids=list(p.pseudo_classes(stage)),
                coordinates='native_depth_gravity',policy=dataset_pseudo_policy(stage),
                annotations=inputs,geometry=inputs,sources=sources,superpoints={},predictions=predictions,
                diagnostic_scene_limit=2)
            (work/f'stage_{stage}_pseudo.json').write_text(json.dumps(value))
            if fault=='changed_prior' and stage==2:(previous/'epoch_1.pth').write_bytes(b'changed')
        elif kind=='audit':
            # Exercise the actual CPU checkpoint auditor on fixture checkpoints.
            return subprocess.run(entry['argv'],stdout=subprocess.DEVNULL,stderr=subprocess.PIPE).returncode
        elif kind=='evaluation':
            context=dict(protocol_id=p.identity,stage=6,method=settings['method'],
                seen_datasets=list(DATASET_ORDER),diagnostic_scene_limit=2)
            metrics={d+'/mAP_'+t:.1 for d in DATASET_ORDER for t in ('0.25','0.50')}
            if fault=='missing_final_domain':metrics.pop('scannetpp/mAP_0.50')
            final=work/'stage_6_scannetpp'
            checkpoint_hash=sha256(final/'epoch_1.pth')
            if fault=='wrong_evaluation_checkpoint':checkpoint_hash='0'*64
            (work/'final_evaluation.json').write_text(json.dumps(dict(protocol=context,scenes=12,metrics=metrics,
                checkpoint_sha256=checkpoint_hash,config_sha256=sha256(final/'resolved_stage.py'),
                annotation_sha256=settings['validation_annotations'])))
        return 0
    return execute


@pytest.mark.parametrize('method',['fine_tuning','pseudo'])
def test_complete_six_stage_control_flow_and_real_cpu_checkpoint_audit(tmp_path,method):
    p,settings,sources,inputs=setup(tmp_path,method);calls=[]
    state=run_sequence(settings,ROOT/'adapters/tools',p,sources,inputs,
        execute=executor(p,settings,sources,inputs,calls))
    assert state['status']=='complete' and state['completed_stages']==list(range(1,7))
    assert [s for kind,s in calls if kind=='teacher']==(list(range(2,7)) if method=='pseudo' else [])
    assert calls[-2:]==[('audit',None),('evaluation',None)]
    audit=json.loads((Path(settings['work_dir'])/'checkpoint_audit.json').read_text())
    assert audit['status']=='passed' and len(audit['stages'])==6 and audit['method']==method
    with pytest.raises(FileExistsError):
        run_sequence(settings,ROOT/'adapters/tools',p,sources,inputs,execute=lambda e:0)


@pytest.mark.parametrize('fault',['teacher_exit','partial_checkpoint','wrong_transfer','nan_optimizer','changed_prior'])
def test_stage_boundary_failure_stops_later_training_and_records_failure(tmp_path,fault):
    p,settings,sources,inputs=setup(tmp_path);calls=[]
    with pytest.raises((RuntimeError,ValueError,FileNotFoundError)):
        run_sequence(settings,ROOT/'adapters/tools',p,sources,inputs,
            execute=executor(p,settings,sources,inputs,calls,fault))
    state=json.loads((Path(settings['work_dir'])/'status.json').read_text())
    assert state['status']=='failed' and state['completed_stages']==[1]
    assert ('training',3) not in calls and ('evaluation',None) not in calls
    if fault=='teacher_exit':assert ('training',2) not in calls


def test_final_evaluation_must_cover_both_thresholds_on_all_six_domains(tmp_path):
    p,settings,sources,inputs=setup(tmp_path);calls=[]
    with pytest.raises(KeyError):
        run_sequence(settings,ROOT/'adapters/tools',p,sources,inputs,
            execute=executor(p,settings,sources,inputs,calls,'missing_final_domain'))
    state=json.loads((Path(settings['work_dir'])/'status.json').read_text())
    assert state['status']=='failed' and state['completed_stages']==list(range(1,7))


def test_plan_teachers_bind_exact_previous_final_checkpoint_and_config(tmp_path):
    p,settings,sources,inputs=setup(tmp_path)
    plan=sequence_plan(settings,ROOT/'adapters/tools')
    teachers=[entry for entry in plan if entry['kind']=='teacher']
    assert len(teachers)==5
    for entry in teachers:
        argv=entry['argv'];stage=entry['stage'];previous=Path(settings['work_dir'])/f'stage_{stage-1}_{DATASET_ORDER[stage-2]}'
        assert argv[argv.index('--checkpoint')+1]==str(previous/'epoch_1.pth')
        assert argv[argv.index('--teacher-config')+1]==str(previous/'resolved_stage.py')
        assert argv[argv.index('--diagnostic-scene-limit')+1]=='2'


def test_evaluation_from_another_checkpoint_cannot_complete_sequence(tmp_path):
    p,settings,sources,inputs=setup(tmp_path);calls=[]
    with pytest.raises(ValueError,match='artifact identities'):
        run_sequence(settings,ROOT/'adapters/tools',p,sources,inputs,
            execute=executor(p,settings,sources,inputs,calls,'wrong_evaluation_checkpoint'))
    assert json.loads((Path(settings['work_dir'])/'status.json').read_text())['status']=='failed'

def test_continuation_plan_never_retrains_prefix(tmp_path):
    p,s,sources,inputs=setup(tmp_path)
    s.update(continue_from='/original',zero_gradient_bbox_exp=True)
    plan=sequence_plan(s,ROOT/'adapters/tools')
    assert [(e['kind'],e.get('stage')) for e in plan[:2]]==[('teacher',3),('training',3)]
    assert [e['stage'] for e in plan if e['kind']=='training']==[3,4,5,6]
    assert all('--zero-gradient-bbox-exp' in e['argv'] for e in plan if e['kind']=='training')

def test_continuation_import_checks_prefix_and_preserves_failed_stage(tmp_path):
    p,s,sources,inputs=setup(tmp_path)
    execute=executor(p,s,sources,inputs,[])
    def fail3(e):return 17 if e.get('stage')==3 else execute(e)
    with pytest.raises(RuntimeError):run_sequence(s,ROOT/'adapters/tools',p,sources,inputs,execute=fail3)
    old=Path(s['work_dir']); old_status=(old/'status.json').read_bytes()
    new=dict(s,work_dir=str(tmp_path/'continued'),continue_from=str(old),zero_gradient_bbox_exp=True)
    calls=[]
    def stop(e):calls.append(e);return 19
    with pytest.raises(RuntimeError):run_sequence(new,ROOT/'adapters/tools',p,sources,inputs,execute=stop)
    state=json.loads((Path(new['work_dir'])/'status.json').read_text())
    assert state['completed_stages']==[1,2] and calls[0]['stage']==3
    assert (Path(new['work_dir'])/'stage_1_scannet').is_symlink()
    assert (old/'status.json').read_bytes()==old_status
    bad=dict(new,work_dir=str(tmp_path/'bad'),batch_size=9)
    with pytest.raises(ValueError,match='recipe differs'):run_sequence(bad,ROOT/'adapters/tools',p,sources,inputs,execute=stop)

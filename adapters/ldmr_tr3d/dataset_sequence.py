"""Sequential TR3D dataset training with strict stage artifact boundaries."""
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path

from ldmr_unidet3d.dataset_protocol import DATASET_ORDER
from ldmr_unidet3d.sequence import sha256, verify_hashes


def sequence_plan(settings, tools):
    work = Path(settings['work_dir'])
    python = settings['python']
    common = ['--exports-json', settings['exports_json']]
    diagnostic = settings.get('diagnostic_scene_limit')
    limit = ['--diagnostic-scene-limit', diagnostic] if diagnostic is not None else []
    result = []
    previous = previous_config = None
    if settings.get('continue_from'):
        previous = work/'stage_2_arkitscenes'/f'epoch_{settings["epochs"]}.pth'
        previous_config = work/'stage_2_arkitscenes'/'resolved_stage.py'
    for stage, domain in enumerate(DATASET_ORDER, 1):
        if settings.get('continue_from') and stage < 3:
            continue
        output = work/f'stage_{stage}_{domain}'
        pseudo = work/f'stage_{stage}_pseudo.json' if settings['method'] in ('pseudo', 'tr3d_obj') and stage > 1 else None
        if pseudo:
            command = [python, tools/'generate_tr3d_dataset_pseudo.py', *common,
                '--teacher-config', previous_config, '--checkpoint', previous,
                '--stage', stage, '--seed', settings['seed'], '--output', pseudo, *limit]
            result.append(dict(kind='teacher',stage=stage,argv=list(map(str,command)),
                log=str(work/f'stage_{stage}_teacher.log')))
        command = [python, tools/'train_tr3d_dataset_stage.py', *common,
            '--stage',stage,'--work-dir',output,'--epochs',settings['epochs'],
            '--repeats',settings['repeats'],'--batch-size',settings['batch_size'],
            '--workers',settings['workers'],'--seed',settings['seed'],
            '--method',settings['method'], *limit]
        if settings.get('zero_gradient_bbox_exp'):command += ['--zero-gradient-bbox-exp']
        if stage > 1 and settings['method'] == 'tr3d_obj':
            command += ['--object-bank', work/f'stage_{stage-1}_object_bank.json']
        if previous:command += ['--previous-checkpoint',previous]
        if pseudo:command += ['--pseudo-labels',pseudo]
        result.append(dict(kind='training',stage=stage,dataset=domain,
            argv=list(map(str,command)),log=str(work/f'stage_{stage}.log')))
        previous=output/f'epoch_{settings["epochs"]}.pth'
        previous_config=output/'resolved_stage.py'
    command=[python,tools/'audit_tr3d_dataset_sequence.py',work,'--epochs',settings['epochs'],
        '--method',settings['method'],'--output',work/'checkpoint_audit.json']
    if diagnostic is not None:command+=['--diagnostic']
    result.append(dict(kind='audit',argv=list(map(str,command)),log=str(work/'checkpoint_audit.log')))
    command=[python,tools/'evaluate_tr3d_dataset_stage.py','--config',previous_config,
        '--checkpoint',previous,'--output',work/'final_evaluation.json']
    result.append(dict(kind='evaluation',argv=list(map(str,command)),log=str(work/'final_evaluation.log')))
    return result


def validate_stage(directory, settings, protocol_id, stage, previous=None, schema=None):
    import torch
    path=Path(directory)/f'epoch_{settings["epochs"]}.pth'
    checkpoint=torch.load(path,map_location='cpu')
    meta=checkpoint.get('meta',{})
    if (meta.get('dataset_incremental_protocol_id') != protocol_id
            or meta.get('dataset_incremental_stage') != stage
            or meta.get('dataset_incremental_method') != settings['method']
            or meta.get('epoch') != settings['epochs']
            or meta.get('dataset_incremental_diagnostic_scene_limit') != settings.get('diagnostic_scene_limit')
            or not checkpoint.get('state_dict') or not checkpoint.get('optimizer')):
        raise ValueError('TR3D stage checkpoint scope or optimizer differs from sequence')
    def finite(value):
        if isinstance(value,torch.Tensor):
            if not torch.isfinite(value).all():raise ValueError('nonfinite TR3D model/optimizer')
        elif isinstance(value,dict):
            for item in value.values():finite(item)
        elif isinstance(value,(list,tuple)):
            for item in value:finite(item)
        elif isinstance(value,float) and not math.isfinite(value):
            raise ValueError('nonfinite TR3D optimizer scalar')
    finite(checkpoint['state_dict']);finite(checkpoint['optimizer'])
    actual={k:(list(v.shape),str(v.dtype)) for k,v in checkpoint['state_dict'].items()}
    if schema is not None and actual != schema:
        raise ValueError('TR3D model tensor schema changed across dataset stages')
    files=[path,Path(directory)/'resolved_stage.py']
    if previous is not None:
        receipt_path=Path(directory)/'loaded_initialization.json'
        receipt=json.loads(receipt_path.read_text())
        if (receipt.get('loaded_state_exact') is not True or receipt.get('stage') != stage
                or receipt.get('protocol_id') != protocol_id
                or receipt.get('checkpoint_sha256') != sha256(previous)
                or receipt.get('matched_tensors') != len(actual)):
            raise ValueError('TR3D actual loaded initialization receipt differs')
        files.append(receipt_path)
    return actual,{str(p):sha256(p) for p in files}


def run_sequence(settings, tools, protocol, sources, inputs, execute=None):
    """Execute real commands by default; injected executors serve CPU tests only."""
    from ldmr_unidet3d.processes import run_managed
    work=Path(settings['work_dir'])
    work.mkdir(parents=True,exist_ok=False)
    plan=sequence_plan(settings,tools)
    for name,value in [('arguments',settings),('plan',plan),('source_hashes',sources),('input_hashes',inputs)]:
        (work/(name+'.json')).write_text(json.dumps(value,indent=2)+'\n')
    state=dict(status='running',pid=os.getpid(),protocol_id=protocol.identity,
        method=settings['method'],diagnostic_scene_limit=settings.get('diagnostic_scene_limit'),
        order=list(DATASET_ORDER),commands=[],completed_stages=[],artifact_hashes={})
    schema=None
    def save():
        state['updated_utc']=datetime.now(timezone.utc).isoformat()
        temp=work/'.status.tmp';temp.write_text(json.dumps(state,indent=2)+'\n');temp.replace(work/'status.json')
    def verify():
        verify_hashes(sources,'TR3D sequence source');verify_hashes(inputs,'TR3D sequence inputs')
        for group in ('artifact_hashes','teacher_hashes'):
            for manifest in state.get(group,{}).values():verify_hashes(manifest,'sealed TR3D stage/teacher')
        if state.get('terminal_artifacts'):verify_hashes(state['terminal_artifacts'],'TR3D final audit/evaluation')
    def actual_execute(entry):
        env=dict(os.environ);env.pop('PYTHONPATH',None)
        def started(pid):entry['pid']=pid;save()
        with open(entry['log'],'xb') as log:
            return run_managed(entry['argv'],stdout=log,env=env,on_started=started)
    try:
        if settings.get('continue_from'):
            original = Path(settings['continue_from']).resolve()
            old = json.loads((original/'status.json').read_text())
            old_args = json.loads((original/'arguments.json').read_text())
            if old.get('status') != 'failed' or old.get('completed_stages') != [1,2]:
                raise ValueError('continuation requires failed run with exactly two accepted stages')
            for key in ('method','epochs','repeats','batch_size','workers','seed','exports_json','diagnostic_scene_limit'):
                if old_args.get(key) != settings.get(key):
                    raise ValueError('continuation recipe differs: '+key)
            if old.get('protocol_id') != protocol.identity or settings['method'] != 'pseudo':
                raise ValueError('continuation protocol/method mismatch')
            verify_hashes(json.loads((original/'source_hashes.json').read_text()),'original continuation sources')
            verify_hashes(json.loads((original/'input_hashes.json').read_text()),'original continuation inputs')
            imported = {}
            for stage in (1,2):
                directory=original/f'stage_{stage}_{DATASET_ORDER[stage-1]}'
                previous=(original/'stage_1_scannet'/f'epoch_{settings["epochs"]}.pth') if stage==2 else None
                schema, artifacts=validate_stage(directory,settings,protocol.identity,stage,previous,schema)
                verify_hashes(old['artifact_hashes'][str(stage)],'original accepted stage')
                (work/directory.name).symlink_to(directory,target_is_directory=True)
                state['artifact_hashes'][str(stage)]=artifacts
                state['completed_stages'].append(stage)
                imported[str(stage)] = artifacts
            state['imported_prefix']=dict(original=str(original),stages=[1,2],artifacts=imported,
                original_status_sha256=sha256(original/'status.json'),
                scope='accepted locally trained prefix; fresh stage-3 optimizer; old failed stage-3 retained separately')
        save();verify()
        for planned in plan:
            verify();entry=dict(planned);state['commands'].append(entry);save()
            entry['returncode']=(execute or actual_execute)(entry);save()
            if entry['returncode'] != 0:
                raise RuntimeError(f'TR3D {entry["kind"]} failed; see {entry["log"]}')
            verify()
            if entry['kind']=='training':
                stage=entry['stage'];directory=work/f'stage_{stage}_{entry["dataset"]}'
                previous=work/f'stage_{stage-1}_{DATASET_ORDER[stage-2]}'/f'epoch_{settings["epochs"]}.pth' if stage>1 else None
                schema,artifacts=validate_stage(directory,settings,protocol.identity,stage,previous,schema)
                if settings['method'] in ('pseudo','tr3d_obj') and stage>1:
                    artifacts[str(work/f'stage_{stage}_pseudo.json')]=sha256(work/f'stage_{stage}_pseudo.json')
                if settings['method'] == 'tr3d_obj':
                    from ldmr_unidet3d.dataset_objects import publish_bank
                    prior = work/f'stage_{stage-1}_object_bank.json'
                    descriptor = publish_bank(settings['exports_json'], stage,
                        work/f'stage_{stage}_objects.pkl', seed=settings['seed'],
                        previous=json.loads(prior.read_text()) if stage > 1 else None)
                    descriptor_path = work/f'stage_{stage}_object_bank.json'
                    with descriptor_path.open('x') as stream:
                        json.dump(descriptor, stream, indent=2)
                    artifacts.update({str(descriptor_path): sha256(descriptor_path),
                                      descriptor['path']: descriptor['sha256']})
                state['artifact_hashes'][str(stage)]=artifacts
                state['completed_stages'].append(stage);save()
            elif entry['kind']=='teacher':
                from ldmr_unidet3d.dataset_pseudo import load_dataset_pseudo
                stage=entry['stage'];previous=work/f'stage_{stage-1}_{DATASET_ORDER[stage-2]}'/f'epoch_{settings["epochs"]}.pth'
                artifact=work/f'stage_{stage}_pseudo.json'
                payload=load_dataset_pseudo(artifact,protocol,stage,sha256(previous),teacher_backbone='TR3D')
                if (payload['teacher_config_sha256']!=sha256(previous.parent/'resolved_stage.py')
                        or payload.get('diagnostic_scene_limit')!=settings.get('diagnostic_scene_limit')
                        or set(payload['predictions'])!=set(settings['train_scene_paths'][DATASET_ORDER[stage-1]])):
                    raise ValueError('TR3D teacher config or diagnostic scope differs from sequence')
                state.setdefault('teacher_hashes',{})[str(stage)]={str(artifact):sha256(artifact)}
            elif entry['kind']=='audit':
                audit=json.loads((work/'checkpoint_audit.json').read_text())
                if audit.get('status')!='passed' or audit.get('method')!=settings['method']:
                    raise ValueError('TR3D final checkpoint audit did not accept the requested method')
                state['audit_sha256']=sha256(work/'checkpoint_audit.json')
                state.setdefault('terminal_artifacts',{})[str(work/'checkpoint_audit.json')]=state['audit_sha256']
            elif entry['kind']=='evaluation':
                report=json.loads((work/'final_evaluation.json').read_text());context=report['protocol']
                if (context['protocol_id']!=protocol.identity or context['stage']!=6
                        or context['method']!=settings['method'] or context['seen_datasets']!=list(DATASET_ORDER)
                        or context.get('diagnostic_scene_limit')!=settings.get('diagnostic_scene_limit')):
                    raise ValueError('TR3D final evaluation protocol differs from sequence')
                if report['scenes']!=sum(settings['scene_counts']['val'].values()):
                    raise ValueError('TR3D final evaluation dropped validation scenes')
                final=work/'stage_6_scannetpp'
                if (report.get('checkpoint_sha256')!=sha256(final/f'epoch_{settings["epochs"]}.pth')
                        or report.get('config_sha256')!=sha256(final/'resolved_stage.py')
                        or report.get('annotation_sha256')!=settings['validation_annotations']):
                    raise ValueError('TR3D final evaluation artifact identities differ from sequence')
                for domain in DATASET_ORDER:
                    for threshold in ('0.25','0.50'):
                        value=report['metrics'][domain+'/mAP_'+threshold]
                        if type(value) not in (int,float) or not math.isfinite(value) or not 0<=value<=1:
                            raise ValueError('TR3D final evaluation requires six finite AP pairs')
                state['evaluation_sha256']=sha256(work/'final_evaluation.json')
                state.setdefault('terminal_artifacts',{})[str(work/'final_evaluation.json')]=state['evaluation_sha256']
        verify();state['status']='complete'
    except BaseException as error:
        state.update(status='failed',error=f'{type(error).__name__}: {error}')
        raise
    finally:save()
    return state

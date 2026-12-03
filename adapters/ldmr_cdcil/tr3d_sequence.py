"""Runnable fresh six-stage TR3D FT/pseudo sequence with sealed boundaries.

Training can finish independently of final pooled evaluation. Never relabel
training completion as an accuracy result. LDMR is not silently approximated.
"""
import argparse
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
from .contract import ORDER,stage_spec
from .preflight import sha256
from ldmr_unidet3d.sequence import verify_hashes


def write_json(path,value):
    path=Path(path);temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2)+'\n');temporary.replace(path)


def prepare(base,exports,upstream,output,method='pseudo',seed=0,workers=2):
    if method not in ('fine_tuning','pseudo','ldmr','tr3d_obj'):raise ValueError('unknown method')
    from mmcv import Config
    from .tr3d_configuration import stage_config
    from ldmr_tr3d.config_io import write_resolved_config
    output=Path(output).resolve();output.mkdir(parents=True,exist_ok=False)
    base=Path(base).resolve();exports=Path(exports).resolve();upstream=Path(upstream).resolve()
    manifest=json.loads(exports.read_text());inputs={str(p):sha256(p) for p in (base,exports)}
    for domain in ORDER:
        for split in ('train','val'):
            file=Path(manifest[domain][split]).resolve();inputs[str(file)]=sha256(file)
            for p,digest in pickle.loads(file.read_bytes())['annotations_sha256'].items():
                inputs[str(Path(p).resolve())]=digest
    repo=Path(__file__).resolve().parents[2]
    for folder in ('adapters','mmdet3d','configs','tools'):
        inputs.update({str(p.resolve()):sha256(p) for p in (repo/folder).rglob('*.py')})
    native=upstream/'configs/unidet3d_1xb8_scannet_s3dis_multiscan_3rscan_scannetpp_arkitscenes.py'
    inputs[str(native)]=sha256(native)
    configs=[]
    for stage in range(1,7):
        work=output/f'stage{stage}'
        cfg=stage_config(Config.fromfile(str(base)).to_dict(),manifest,upstream,stage,work,
            previous=work/'init.pth' if stage>1 else None,seed=seed,workers=workers)
        cfg['cdcil'].update(requested_method=method,training_driver='ldmr_cdcil.tr3d_train',
                            production_ready=False,readiness='training_only_evaluation_pending')
        path=output/f'stage{stage}_base.py';write_resolved_config(Config(cfg),path)
        inputs[str(path)]=sha256(path);configs.append(str(path))
    verify_hashes(inputs,'TR3D preparation')
    receipt=dict(status='prepared',method=method,seed=seed,workers=workers,output=str(output),
        base=str(base),exports=str(exports),upstream=str(upstream),configs=configs,inputs=inputs,
        stages=[],pseudo=[],banks=[],ld_contexts=[],evaluation='pending_separate_pooled_evaluator')
    write_json(output/'receipt.json',receipt);return receipt


def execute(receipt_path,diagnostic_updates=None):
    from mmcv import Config
    from .tr3d_transition import expand_checkpoint
    from .tr3d_pseudo import validate_teacher
    from .tr3d_pseudo_configuration import configure
    from ldmr_tr3d.config_io import write_resolved_config
    import torch
    receipt_path=Path(receipt_path).resolve();r=json.loads(receipt_path.read_text())
    if r['status']!='prepared' or r['stages']:raise ValueError('sequence execution requires fresh prepared state')
    if diagnostic_updates is not None and (type(diagnostic_updates) is not int or diagnostic_updates<1):
        raise ValueError('diagnostic update count must be positive')
    verify_hashes(r['inputs'],'TR3D sequence')
    output=Path(r['output']);r['status']='running';write_json(receipt_path,r)
    def publish_objects(stage):
        from ldmr_unidet3d.dataset_objects import publish_bank
        prior = r['banks'][-1] if stage > 1 else None
        bank = publish_bank(r['exports'], stage, output/f'objects_stage{stage}.pkl',
                            previous=prior, seed=r['seed'])
        r['banks'].append(bank)
        write_json(receipt_path, r)

    previous=None
    try:
        if r.get('shared_stage1'):
            if diagnostic_updates or r.get('stage1_donor'):
                raise ValueError('shared stage1 cannot combine with diagnostics or repair donors')
            from .shared_stage1 import adopt
            previous=adopt(r,output/'shared_stage1')
            r['stages'].append(previous);write_json(receipt_path,r)
            if r['method'] == 'tr3d_obj':
                publish_objects(1)
        if r.get('stage1_donor'):
            if diagnostic_updates or r['method']!='pseudo':raise ValueError('stage1 repair adoption is production pseudo only')
            from .tr3d_recovery import verify_donor
            previous=verify_donor(r['stage1_donor'],r)
            r['stages'].append(previous);write_json(receipt_path,r)
        for stage in range(2 if previous else 1,2 if diagnostic_updates else 7):
            verify_hashes(r['inputs'],'TR3D stage boundary')
            work=output/f'stage{stage}';work.mkdir(exist_ok=False)
            cfg=Config.fromfile(r['configs'][stage-1]);options=None
            stage_inputs=dict(r['inputs'])
            if previous:
                verify_hashes({previous['checkpoint']:previous['sha256']},'TR3D previous teacher')
                validate_teacher(torch.load(previous['checkpoint'],map_location='cpu'),stage-1,r['method'])
                init=work/'init.pth';expand_checkpoint(previous['checkpoint'],stage-1,stage,init)
                stage_inputs[str(init)]=sha256(init)
                if r['method'] in ('pseudo','ldmr','tr3d_obj'):
                    command=[sys.executable,'-m','ldmr_cdcil.tr3d_collect_pseudo',
                        '--base',r['base'],'--exports',r['exports'],'--upstream',r['upstream'],
                        '--stage',str(stage),'--checkpoint',previous['checkpoint'],
                        '--output',str(output/f'pseudo_stage{stage}'),'--teacher-method',r['method'],
                        '--seed',str(r['seed'])]
                    # The teacher is a single model on the first visible GPU.
                    env=dict(os.environ,CUDA_VISIBLE_DEVICES=os.environ.get('CUDA_VISIBLE_DEVICES','0,1').split(',')[0])
                    with (output/f'pseudo_stage{stage}.log').open('w') as log:
                        subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
                    artifact=json.loads((output/f'pseudo_stage{stage}/receipt.json').read_text())
                    if artifact['analysis_only']:raise ValueError('production sequence received diagnostic teacher artifact')
                    options=dict(path=artifact['artifact'],digest=artifact['artifact_sha256'],
                        teacher_sha256=previous['sha256'],teacher_method=r['method'])
                    stage_inputs[artifact['artifact']]=artifact['artifact_sha256']
                    r['pseudo'].append(artifact);write_json(receipt_path,r)
            if r['method'] == 'pseudo':
                cfg = Config(configure(cfg.to_dict(), options))
            if r['method'] == 'tr3d_obj':
                bank = r['banks'][-1] if stage > 1 else None
                if bank:
                    stage_inputs[bank['path']] = bank['sha256']
                cfg = Config(configure(cfg.to_dict(), options, method='tr3d_obj', object_bank=bank))
            if r['method']=='ldmr':
                from .tr3d_ld import prepare as prepare_ld
                from .tr3d_ldmr_configuration import configure as configure_ldmr
                from .bank import replay_seats
                from .ldmr_sequence import verify_bank_boundary
                for bank in r['banks']:
                    replay_seats(bank['path'],bank['stage'],bank['sha256'],detector='tr3d')
                    verify_bank_boundary(bank,r['stages'])
                if len(r['banks'])!=stage-1:raise ValueError('LDMR bank chain incomplete')
                bank=r['banks'][-1] if stage>1 else None
                seats=replay_seats(bank['path'],stage-1,bank['sha256'],detector='tr3d') if bank else []
                base=Config.fromfile(r['base']).to_dict();exports=json.loads(Path(r['exports']).read_text())
                context=prepare_ld(base,exports,r['upstream'],stage,seats,output/f'ld_context_stage{stage}',seed=r['seed'],exports_path=r['exports'])
                cfg=Config(configure_ldmr(cfg.to_dict(),base,exports,r['upstream'],context,artifact_options=options,bank=bank))
                stage_inputs[context['path']]=context['sha256'];r['ld_contexts'].append(context)
                write_json(receipt_path,r)
            path=work/'config.py';write_resolved_config(cfg,path)
            stage_inputs[str(path)]=sha256(path)
            inputs_path=work/'inputs.json';write_json(inputs_path,stage_inputs)
            command=[sys.executable,'-m','torch.distributed.run','--standalone','--nproc_per_node=2',
                '-m','ldmr_cdcil.tr3d_train','--config',str(path),'--inputs',str(inputs_path)]
            if diagnostic_updates:command+=['--diagnostic-updates',str(diagnostic_updates)]
            with (output/f'stage{stage}.log').open('w') as log:
                subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
            previous=json.loads((work/'completion.json').read_text())
            verify_hashes(stage_inputs,'TR3D finished stage inputs')
            verify_hashes({previous['checkpoint']:previous['sha256']},'TR3D completed checkpoint')
            validate_teacher(torch.load(previous['checkpoint'],map_location='cpu'),stage,r['method'],bool(diagnostic_updates))
            if bool(previous['analysis_only'])!=bool(diagnostic_updates):raise ValueError('checkpoint diagnostic status differs')
            r['stages'].append(previous);write_json(receipt_path,r)
            if r['method'] == 'tr3d_obj' and diagnostic_updates is None:
                publish_objects(stage)
            if r['method']=='ldmr' and diagnostic_updates is None:
                from .bank import publish
                from .ldmr_sequence import verify_final_observation,verify_bank_boundary
                collection=work/'aligned_ld'
                boundary=verify_final_observation(collection,stage,previous,detector='tr3d')
                prior=r['banks'][-1] if stage>1 else None
                bank=publish(stage,r['exports'],collection,sha256(collection/'complete.json'),output/f'bank_stage{stage}',
                    seed=r['seed'],previous=prior['path'] if prior else None,
                    previous_sha256=prior['sha256'] if prior else None,detector='tr3d')
                bank.update(stage=stage,final_observation=boundary);r['banks'].append(bank)
                verify_bank_boundary(bank,r['stages']);write_json(receipt_path,r)
        r['status']='diagnostic_complete' if diagnostic_updates else 'training_complete_evaluation_pending'
    except Exception as exc:
        r.update(status='failed',error=repr(exc));raise
    finally:write_json(receipt_path,r)
    return r


def main():
    p=argparse.ArgumentParser();p.add_argument('--receipt');p.add_argument('--execute',action='store_true')
    for key in ('base','exports','upstream','output'):p.add_argument('--'+key)
    p.add_argument('--method',choices=['fine_tuning','pseudo','ldmr','tr3d_obj'],default='pseudo')
    p.add_argument('--seed',type=int,default=0);p.add_argument('--workers',type=int,default=2)
    p.add_argument('--diagnostic-updates',type=int)
    p.add_argument('--shared-stage1',help='sealed compatible stage1 bundle; skips stage1 training')
    a=p.parse_args()
    if a.receipt:receipt=Path(a.receipt)
    else:
        if not all((a.base,a.exports,a.upstream,a.output)):p.error('preparation needs base, exports, upstream and output')
        prepare(a.base,a.exports,a.upstream,a.output,a.method,a.seed,a.workers)
        receipt=Path(a.output)/'receipt.json'
    if a.shared_stage1:
        from .shared_stage1 import attach
        attach(receipt,a.shared_stage1)
    if a.execute:execute(receipt,a.diagnostic_updates)


if __name__=='__main__':main()

"""Two-rank aligned TR3D stage runner; fresh optimizer and explicit completion."""
import argparse
import json
import logging
from pathlib import Path
import torch
from mmcv import Config
from mmcv.parallel import MMDistributedDataParallel
from mmcv.runner import (init_dist, build_optimizer, build_runner, Hook,
                         DistSamplerSeedHook)
from mmcv.runner.checkpoint import save_checkpoint
from mmdet.apis import set_random_seed
from mmdet3d.datasets import build_dataset
from mmdet3d.models import build_model
from .contract import PROTOCOL_ID, stage_spec
from .tr3d_configuration import build_train_loader
from .tr3d_pseudo import method_id, validate_teacher
from .preflight import sha256
from ldmr_unidet3d.sequence import verify_hashes
from . import tr3d_dataset, tr3d_transforms
import ldmr_tr3d.finite_optimizer
from . import tr3d_ld_hooks


class DiagnosticStop(Exception): pass


class Progress(Hook):
    def __init__(self, stage, method, diagnostic_updates=None):
        self.stage,self.method,self.limit=stage,method,diagnostic_updates
        self.losses=[]

    def before_run(self, runner):
        if runner.optimizer.state: raise ValueError('new stage optimizer is not empty')
        self.initial=runner.model.module.head.cls_conv.kernel.detach().clone()

    def after_train_iter(self, runner):
        loss=float(runner.outputs['loss'].detach().cpu())
        if not torch.isfinite(torch.tensor(loss)): raise ValueError('nonfinite training loss')
        if len(self.losses)<10:self.losses.append(loss)
        if runner.iter==0 or (runner.iter+1)%50==0:
            runner.logger.info('stage=%s epoch=%s update=%s loss=%.7f',
                               self.stage,runner.epoch+1,runner.iter+1,loss)
        if self.limit and runner.iter+1==self.limit:
            if torch.equal(self.initial,runner.model.module.head.cls_conv.kernel):
                raise ValueError('diagnostic did not update classifier')
            raise DiagnosticStop()


def train(config, inputs, diagnostic_updates=None, diagnostic_backend="nccl"):
    cfg=Config.fromfile(config)
    stage=cfg.cdcil.stage;method=cfg.cdcil.method;spec=stage_spec(stage)
    if method not in ('fine_tuning','pseudo','ldmr','tr3d_obj'):raise ValueError('unknown TR3D method')
    if diagnostic_updates is not None and (type(diagnostic_updates) is not int or diagnostic_updates<1):
        raise ValueError('diagnostic updates must be positive')
    verify_hashes(inputs,'aligned TR3D prepared input')
    if diagnostic_backend not in ('nccl','gloo') or (diagnostic_backend!='nccl' and diagnostic_updates is None):
        raise ValueError('alternate distributed backend is diagnostic only')
    init_dist('pytorch',backend=diagnostic_backend);rank=torch.distributed.get_rank()
    try:
        if torch.distributed.get_world_size()!=2:raise ValueError('aligned TR3D requires two ranks')
        set_random_seed(cfg.seed)
        if method == 'tr3d_obj' and stage > 1:
            from ldmr_tr3d import dataset_objects  # register legacy pipeline
        ds=build_dataset(cfg.data.train)
        expected_steps=spec['steps_per_epoch'];expected_total=spec['optimizer_steps']
        if method=='ldmr':
            from .ldmr_method import exposure
            from .bank import replay_seats
            from .tr3d_replay import build_replay_loader
            seats=replay_seats(cfg.cdcil.bank['path'],stage-1,cfg.cdcil.bank['sha256'],detector='tr3d') if stage>1 else []
            allocation=exposure(stage,len(seats))
            if cfg.cdcil.exposure!=allocation or cfg.cdcil.method_id!=method_id('ldmr'):
                raise ValueError('LDMR exposure/method configuration differs')
            if stage>1 and ds.replay_ids!=[s['lidar_path'] for s in seats]:
                raise ValueError('replay dataset differs from sealed bank')
            expected_steps=allocation['steps_per_epoch'];expected_total=allocation['optimizer_steps']
            loader=(build_replay_loader(ds,rank,seed=cfg.seed,workers=cfg.data.workers_per_gpu) if stage>1 else
                    build_train_loader(ds,rank=rank,seed=cfg.seed,workers=cfg.data.workers_per_gpu))
        else:
            loader=build_train_loader(ds,rank=rank,seed=cfg.seed,workers=cfg.data.workers_per_gpu)
        if len(loader)!=expected_steps:raise ValueError('stage exposure differs')
        model=build_model(cfg.model)
        if cfg.load_from:
            expected=torch.load(cfg.load_from,map_location='cpu')['state_dict']
            model.load_state_dict(expected,strict=True)
            if any(not torch.equal(v,model.state_dict()[k]) for k,v in expected.items()):
                raise ValueError('stage initialization tensors changed during loading')
        model=MMDistributedDataParallel(model.cuda(),device_ids=[torch.cuda.current_device()],
            broadcast_buffers=False,find_unused_parameters=True)
        optimizer=build_optimizer(model,cfg.optimizer)
        meta=dict(cdcil_protocol_id=PROTOCOL_ID,cdcil_detector='tr3d',cdcil_stage=stage,
            cdcil_method=method,cdcil_method_id=method_id(method),
            analysis_only=diagnostic_updates is not None,prepared_inputs=inputs)
        if method=='ldmr':meta.update(cdcil_replay_seats=len(seats),cdcil_exposure=allocation)
        logger=logging.getLogger('aligned_tr3d');logger.setLevel(logging.INFO)
        logger.addHandler(logging.StreamHandler())
        runner=build_runner(cfg.runner,default_args=dict(model=model,optimizer=optimizer,
            work_dir=cfg.work_dir,logger=logger,meta=meta))
        runner.cfg=cfg
        runner.register_training_hooks(cfg.lr_config,cfg.optimizer_config,
            cfg.checkpoint_config if diagnostic_updates is None else None,
            dict(interval=50,hooks=[dict(type='TextLoggerHook')]))
        runner.register_custom_hooks(cfg.custom_hooks)
        runner.register_hook(DistSamplerSeedHook())
        probe=Progress(stage,method,diagnostic_updates);runner.register_hook(probe,priority='LOWEST')
        diagnostic_stopped=False
        try:runner.run([loader],[('train',1)])
        except DiagnosticStop:
            diagnostic_stopped=True
        if bool(diagnostic_updates)!=diagnostic_stopped:raise ValueError('unexpected runner termination')
        verify_hashes(inputs,'aligned TR3D stage boundary')
        if diagnostic_updates is None and (runner.epoch!=spec['epochs'] or runner.iter!=expected_total):
            raise ValueError('runner did not complete the prescribed epoch/update counts')
        if method=='ldmr' and diagnostic_updates is None:
            from .ld_collection import load
            collection=Path(cfg.work_dir)/'aligned_ld'
            load(collection,stage,sha256(collection/'complete.json'),detector='tr3d')
        path=Path(cfg.work_dir)/('analysis_only.pth' if diagnostic_updates else 'complete.pth')
        meta.update(epoch=runner.epoch,iter=runner.iter+(1 if diagnostic_stopped else 0))
        if rank==0:
            save_checkpoint(model.module,str(path),optimizer=optimizer,meta=meta)
            checkpoint=torch.load(path,map_location='cpu')
            validate_teacher(checkpoint,stage,method,diagnostic=bool(diagnostic_updates))
            report=dict(status='diagnostic_complete' if diagnostic_updates else 'complete',
                stage=stage,method=method,analysis_only=bool(diagnostic_updates),
                checkpoint=str(path),sha256=sha256(path),epoch=meta['epoch'],iter=meta['iter'],
                fresh_optimizer=True,first_losses=probe.losses)
            (Path(cfg.work_dir)/'completion.json').write_text(json.dumps(report,indent=2)+'\n')
        torch.distributed.barrier()
    finally:torch.distributed.destroy_process_group()


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--config',required=True);p.add_argument('--inputs',required=True)
    p.add_argument('--diagnostic-updates',type=int)
    p.add_argument('--diagnostic-backend',choices=['nccl','gloo'],default='nccl')
    a=p.parse_args();train(a.config,json.loads(Path(a.inputs).read_text()),a.diagnostic_updates,a.diagnostic_backend)


if __name__=='__main__':main()

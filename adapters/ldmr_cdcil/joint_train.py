"""Fresh native joint training; diagnostic interruption cannot mark completion."""
import argparse,json,logging
from pathlib import Path
import torch
from .joint_contract import contract,identity,validate_completed
from .preflight import sha256
from ldmr_unidet3d.sequence import verify_hashes


class DiagnosticStop(Exception):pass


def train(config,inputs,detector,diagnostic_updates=None):
    c=contract(detector);diagnostic=diagnostic_updates is not None
    if diagnostic and (type(diagnostic_updates) is not int or diagnostic_updates<1):raise ValueError('invalid diagnostic limit')
    verify_hashes(inputs,'joint training inputs')
    if detector=='tr3d':
        from mmcv import Config
        from mmcv.runner import Hook,init_dist,build_runner,build_optimizer,DistSamplerSeedHook
        from mmcv.parallel import MMDistributedDataParallel,collate
        from mmdet.apis import set_random_seed
        from mmdet3d.datasets import build_dataset
        from mmdet3d.models import build_model
        from torch.utils.data import DataLoader,DistributedSampler
        from functools import partial
        from .tr3d_configuration import seed_worker
        from . import tr3d_joint_dataset,tr3d_joint_head,tr3d_transforms
        import ldmr_tr3d.finite_optimizer
        cfg=Config.fromfile(config);init_dist('pytorch',backend='gloo' if diagnostic else 'nccl')
        rank=torch.distributed.get_rank();set_random_seed(cfg.seed)
        ds=build_dataset(cfg.data.train);sampler=DistributedSampler(ds,num_replicas=2,rank=rank,seed=cfg.seed,drop_last=False)
        loader=DataLoader(ds,batch_size=4,sampler=sampler,num_workers=cfg.data.workers_per_gpu,drop_last=False,
            collate_fn=partial(collate,samples_per_gpu=4),worker_init_fn=partial(seed_worker,workers=cfg.data.workers_per_gpu,rank=rank,seed=cfg.seed))
        if len(ds)!=c['samples_per_epoch'] or len(loader)!=c['steps_per_epoch']:raise ValueError('joint exposure differs')
        model=build_model(cfg.model);model=MMDistributedDataParallel(model.cuda(),device_ids=[torch.cuda.current_device()],broadcast_buffers=False,find_unused_parameters=True)
        optimizer=build_optimizer(model,cfg.optimizer)
        runner=build_runner(cfg.runner,default_args=dict(model=model,optimizer=optimizer,work_dir=cfg.work_dir,logger=logging.getLogger('joint')))
        runner.register_training_hooks(cfg.lr_config,cfg.optimizer_config,None if diagnostic else cfg.checkpoint_config,dict(interval=50,hooks=[dict(type='TextLoggerHook')]))
        runner.register_custom_hooks(cfg.custom_hooks);runner.register_hook(DistSamplerSeedHook())
        head='head.cls_conv.kernel'
    else:
        from mmengine import Config
        from mmengine.runner import Runner
        from mmengine.hooks import Hook
        cfg=Config.fromfile(config)
        if diagnostic:cfg.env_cfg.dist_cfg.backend='gloo'
        cfg.optim_wrapper.clip_grad.update(error_if_nonfinite=True)
        runner=Runner.from_cfg(cfg);loader=None;head='decoder.outs_cls.2.weight'
    if cfg.cdcil.joint_protocol_id!=identity(detector) or cfg.cdcil.method!='joint':raise ValueError('joint config identity differs')
    meta=dict(cdcil_method='joint',cdcil_detector=detector,joint_protocol_id=identity(detector),analysis_only=diagnostic,inputs=inputs)
    runner.meta=dict(getattr(runner,'meta',{}) or {},**meta)
    class Probe(Hook):
        def before_train(self,r):
            if detector=='unidet3d':
                if len(r.train_dataloader.dataset)!=c['samples_per_epoch'] or len(r.train_dataloader)!=c['steps_per_epoch'] or r.optim_wrapper.optimizer.state:
                    raise ValueError('joint exposure or fresh optimizer differs')
                self.initial=r.model.module.state_dict()[head].detach().clone()
        def before_run(self,r):
            self.losses=[]
            if detector=='tr3d':
                if r.optimizer.state:raise ValueError('joint optimizer is not fresh')
                self.initial=r.model.module.state_dict()[head].detach().clone()
        def after_train_iter(self,r,*args,**kwargs):
            if detector=='tr3d':
                loss=float(r.outputs['loss'].detach());self.losses.append(loss)
                if not torch.isfinite(torch.tensor(loss)):raise ValueError('joint loss is nonfinite')
            if diagnostic and r.iter+1>=diagnostic_updates:raise DiagnosticStop()
    probe=Probe();runner.register_hook(probe,priority='LOWEST');stopped=False
    try:
        if detector=='tr3d':runner.run([loader],[('train',1)])
        else:runner.train()
    except DiagnosticStop:stopped=True
    if stopped!=diagnostic:raise ValueError('joint training ended unexpectedly')
    if torch.distributed.get_world_size()!=2:raise ValueError('joint requires two ranks')
    rank=torch.distributed.get_rank();model=runner.model.module
    if torch.equal(probe.initial,model.state_dict()[head]):raise ValueError('joint classifier did not update')
    meta.update(epoch=runner.epoch,iter=runner.iter+(1 if diagnostic else 0))
    if not diagnostic:validate_completed(meta,detector)
    verify_hashes(inputs,'joint finished inputs')
    if rank==0:
        path=Path(cfg.work_dir)/('analysis_only.pth' if diagnostic else 'complete.pth')
        torch.save(dict(state_dict=model.state_dict(),meta=meta),path)
        (Path(cfg.work_dir)/'completion.json').write_text(json.dumps(dict(status='diagnostic_complete' if diagnostic else 'training_complete_evaluation_pending',
            detector=detector,method='joint',analysis_only=diagnostic,checkpoint=str(path),sha256=sha256(path),epoch=meta['epoch'],iter=meta['iter'],first_losses=probe.losses[:10]),indent=2)+'\n')
    torch.distributed.barrier();torch.distributed.destroy_process_group()


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--inputs',required=True)
    p.add_argument('--detector',choices=['tr3d','unidet3d'],required=True);p.add_argument('--diagnostic-updates',type=int)
    p.add_argument('--upstream')
    a=p.parse_args()
    if a.detector=='unidet3d':
        from .configuration import activate
        activate(a.upstream)
    train(a.config,json.loads(Path(a.inputs).read_text()),a.detector,a.diagnostic_updates)


if __name__=='__main__':main()

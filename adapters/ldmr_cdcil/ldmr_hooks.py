"""LDMR-specific checkpoint identity; FT exposure is never reused for replay."""
from mmengine.hooks import Hook
from mmdet3d.registry import HOOKS
from .contract import PROTOCOL_ID,stage_spec
from .ldmr_method import identity,exposure


@HOOKS.register_module()
class LDMRCDCILCheckpointHook(Hook):
    def __init__(self,stage):self.stage=stage

    def before_train(self,runner):
        import torch
        from .replay_sampling import CDCILExtraReplaySampler
        from .bank import replay_seats
        cfg=runner.cfg.cdcil
        if (cfg.get('method')!='ldmr' or cfg.get('method_id')!=identity()
                or cfg.get('pending_method') or cfg.get('awaiting_pseudo')):
            raise ValueError('LDMR stage must have finalized configuration and method identity')
        if not torch.distributed.is_initialized() or torch.distributed.get_world_size()!=2:
            raise ValueError('aligned LDMR requires two ranks')
        if self.stage>1:
            bank=cfg['bank']
            seats=replay_seats(bank['path'],self.stage-1,bank['sha256'])
            sampler=runner.train_dataloader.sampler
            if not isinstance(sampler,CDCILExtraReplaySampler) or sampler.stage!=self.stage:
                raise ValueError('LDMR requires its aligned extra-memory sampler')
            if sampler.replay_ids!=[s['lidar_path'] for s in seats]:
                raise ValueError('LDMR sampler differs from the sealed preceding bank')
            self.exposure=exposure(self.stage,len(seats))
            if sampler.replay_total!=self.exposure['replay_padded_draws']:
                raise ValueError('LDMR replay allocation differs from method identity')
        else:
            if cfg.get('bank'):raise ValueError('stage1 cannot consume a replay bank')
            self.exposure=exposure(1,0)
        if (runner.train_dataloader.batch_size!=4 or len(runner.train_dataloader)!=self.exposure['steps_per_epoch']
                or runner.max_epochs!=stage_spec(self.stage)['epochs']
                or runner.epoch!=0 or runner.iter!=0 or runner.optim_wrapper.optimizer.state):
            raise ValueError('LDMR requires fresh optimizers and exact current plus replay exposure')
        if self.stage>1:
            model=runner.model.module if hasattr(runner.model,'module') else runner.model
            expected=torch.load(runner.cfg.load_from,map_location='cpu')['state_dict']
            actual=model.state_dict()
            if set(expected)!=set(actual) or any(not torch.equal(expected[k],actual[k].detach().cpu()) for k in expected):
                raise ValueError('expanded LDMR checkpoint tensors differ after actual load')

    def before_save_checkpoint(self,runner,checkpoint):
        if not hasattr(self,'exposure'):
            raise ValueError('LDMR checkpoint cannot be stamped before exposure validation')
        checkpoint.setdefault('meta',{}).update(cdcil_protocol_id=PROTOCOL_ID,cdcil_stage=self.stage,
            cdcil_method='ldmr',cdcil_method_id=identity(),cdcil_replay_seats=self.exposure['replay_seats'],
            cdcil_exposure=self.exposure)

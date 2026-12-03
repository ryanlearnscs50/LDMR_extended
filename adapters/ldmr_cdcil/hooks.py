"""Record protocol identity and check actual exposure without changing losses."""
from mmengine.hooks import Hook
from mmdet3d.registry import HOOKS
from .contract import PROTOCOL_ID, stage_spec


@HOOKS.register_module()
class ReferenceCDCILCheckpointHook(Hook):
    def __init__(self, stage):
        self.stage = stage

    def before_train(self, runner):
        import torch
        import torch.distributed as dist
        spec = stage_spec(self.stage)
        cdcil = getattr(runner.cfg, 'cdcil', {})
        if cdcil.get('pending_method'):
            raise ValueError('stage template must be finalized by its method runner')
        if not dist.is_initialized() or dist.get_world_size() != 2:
            raise ValueError('reference training requires 2 processes x batch 4')
        if (runner.train_dataloader.batch_size != 4
                or len(runner.train_dataloader) != spec['steps_per_epoch']
                or runner.max_epochs != spec['epochs']):
            raise ValueError('actual optimizer exposure differs from reference')
        if runner.optim_wrapper.optimizer.state:
            raise ValueError('reference stage must start with a fresh optimizer')
        if self.stage > 1:
            # Runner loads with strict=False; refuse silently missing or altered
            # weights after initialization, sparse conversion and checkpoint load.
            expected = torch.load(runner.cfg.load_from, map_location='cpu')['state_dict']
            model = runner.model.module if hasattr(runner.model, 'module') else runner.model
            actual = model.state_dict()
            if set(expected) != set(actual):
                raise ValueError('expanded checkpoint/model keys differ')
            mismatches = [key for key in expected
                          if not torch.equal(expected[key], actual[key].detach().cpu())]
            if mismatches:
                raise ValueError(f'expanded weights changed during loading: {mismatches[:10]}')

    def before_save_checkpoint(self, runner, checkpoint):
        checkpoint.setdefault('meta', {}).update(cdcil_protocol_id=PROTOCOL_ID,
            cdcil_stage=self.stage, cdcil_method='fine_tuning')


@HOOKS.register_module()
class PseudoCDCILCheckpointHook(ReferenceCDCILCheckpointHook):
    """Same exposure/load guards, with an explicit method checkpoint identity."""
    method = 'pseudo'
    extra_memory = 'none'

    def before_train(self, runner):
        from .methods import method_id
        if (runner.cfg.cdcil.get('method') != self.method
                or runner.cfg.cdcil.get('method_id') != method_id(self.method)
                or runner.cfg.cdcil.get('awaiting_pseudo', False)):
            raise ValueError('pseudo training configuration is incomplete or mismatched')
        super().before_train(runner)

    def before_save_checkpoint(self, runner, checkpoint):
        from .methods import method_id
        super().before_save_checkpoint(runner, checkpoint)
        checkpoint['meta'].update(cdcil_method=self.method, cdcil_method_id=method_id(self.method),
                                  cdcil_extra_memory=self.extra_memory)


@HOOKS.register_module()
class ObjectCDCILCheckpointHook(PseudoCDCILCheckpointHook):
    method = 'tr3d_obj'
    extra_memory = 'prior_native_object_crops'

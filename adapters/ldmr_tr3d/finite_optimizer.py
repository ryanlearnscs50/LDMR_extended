"""Stop dataset training before a nonfinite loss/gradient can update weights."""
import json
from pathlib import Path

import torch
from mmcv.runner import HOOKS, OptimizerHook


@HOOKS.register_module()
class FiniteOptimizerHook(OptimizerHook):
    """Keep the original clipped optimizer path, rejecting invalid updates.

    This does not skip batches, replace losses, or repair numerical divergence.
    A failure receipt identifies the iteration and affected parameter gradients.
    """
    def __init__(self, grad_clip, **kwargs):
        if not grad_clip or grad_clip.get('error_if_nonfinite') is False:
            raise ValueError('FiniteOptimizerHook requires strict gradient clipping')
        super().__init__(grad_clip=dict(grad_clip, error_if_nonfinite=True), **kwargs)

    def after_train_iter(self, runner):
        try:
            if not bool(torch.isfinite(runner.outputs['loss']).all()):
                raise FloatingPointError('nonfinite training loss before backward')
            # Parent clips immediately after backward and before optimizer.step.
            # error_if_nonfinite rejects NaN/Inf gradients and norm overflow.
            super().after_train_iter(runner)
        except (RuntimeError, FloatingPointError) as exc:
            bad = [name for name, parameter in runner.model.named_parameters()
                   if parameter.grad is not None
                   and not bool(torch.isfinite(parameter.grad).all())]
            receipt = dict(epoch=int(runner.epoch) + 1, iteration=int(runner.iter) + 1,
                           error=str(exc), nonfinite_gradient_parameters=bad,
                           scope='Optimizer hook failed; training must stop. No batch skipping.')
            (Path(runner.work_dir) / 'optimizer_failure.json').write_text(
                json.dumps(receipt, indent=2, allow_nan=False) + '\n')
            raise

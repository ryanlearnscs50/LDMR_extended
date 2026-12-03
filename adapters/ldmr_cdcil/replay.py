"""Growing-vocabulary replay primitives; replay remains additional memory.

The caller still owns bank selection and sampling. These functions do not
replace reference current-domain partitions or claim a validated LDMR runner.
"""
from copy import deepcopy
from pathlib import Path
import numpy as np
import torch
from mmcv.transforms import BaseTransform
from mmdet3d.registry import TRANSFORMS
from .contract import ORDER, stage_spec
from .contexts import replay_to_stage


@TRANSFORMS.register_module()
class CDCILReplayTargets(BaseTransform):
    """Convert saved native/revealed labels without filtering boxes or masks.

    Install immediately after the loader/mapper that emits the declared saved
    label space, before any other class remapping. Context must come from the
    verified bank receipt, not be guessed from label range.
    """
    def __init__(self, context, target_stage):
        self.context = deepcopy(context)
        self.target_stage = target_stage
        replay_to_stage(np.empty(0, dtype=np.int64), self.context, target_stage)

    def transform(self, results):
        if 'cdcil_replay_target_stage' in results:
            raise ValueError('replay labels remapped twice')
        domain = self.context['dataset']
        if domain not in Path(results['lidar_path']).parts:
            raise ValueError('saved replay domain does not match scene path')
        labels = results['gt_labels_3d']
        is_tensor = isinstance(labels, torch.Tensor)
        values = labels.detach().cpu().numpy() if is_tensor else np.asarray(labels)
        mapped = replay_to_stage(values, self.context, self.target_stage)
        for field in ('gt_bboxes_3d', 'gt_sp_masks'):
            if field in results and len(results[field]) != len(values):
                raise ValueError('replay targets do not align with saved label rows')
        results['gt_labels_3d'] = (torch.as_tensor(mapped, device=labels.device)
                                   if is_tensor else mapped)
        results['cdcil_replay_target_stage'] = self.target_stage
        return results


def replay_training_model_config(stage):
    """Keep native training geometry but expose the student slice for replay.

    Reference FT earlier-domain slices are monitoring-only canonical vocabularies.
    Replay targets are now student-stage indices, so replay domains need the same
    revealed decoder slice as the current domain. Head rows do not change.
    """
    from incremental.config_builders import load_joint_cfg, dataset_registry, build_model_cfg
    spec = stage_spec(stage)
    if stage == 1:
        raise ValueError('stage1 has no replay')
    base = load_joint_cfg()
    registry = dataset_registry(base)
    entries = [(name, spec['classes'], None) for name in ORDER[:stage]]
    return build_model_cfg(base.model, registry, entries, model_type='UniDet3DIncremental')

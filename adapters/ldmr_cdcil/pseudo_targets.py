"""Offline pseudo targets for native box-supervised reference pipelines.

Mask-derived supervision needs a separate integration: bbox_by_mask rebuilds
boxes in the detector and would discard additions. Refuse that path here.
"""
from copy import deepcopy
from pathlib import Path
import numpy as np
import torch
from mmcv.transforms import BaseTransform
from mmdet3d.registry import TRANSFORMS
from .contract import stage_spec
from .labels import remap
from .method_inference import select_pseudo
from .pseudo_artifact import load


@TRANSFORMS.register_module()
class CDCILMergePseudoBoxes(BaseTransform):
    def __init__(self, path, artifact_sha256, stage, expected_points, teacher_sha256,
                 allow_diagnostic=False, teacher_method='fine_tuning'):
        self.stage = stage
        self.payload = load(path, artifact_sha256, stage, expected_points,
                            teacher_sha256, allow_diagnostic=allow_diagnostic, teacher_method=teacher_method)

    def transform(self, results):
        from ldmr_unidet3d.dataset_pseudo import aabb_envelopes
        if 'cdcil_pseudo_count' in results:
            raise ValueError('pseudo targets merged twice')
        if 'pts_instance_mask' in results or 'gt_sp_masks' in results:
            raise ValueError('mask-derived targets require separate pseudo integration')
        key = str(Path(results['lidar_path']).resolve())
        if key not in self.payload['predictions']:
            raise ValueError('teacher artifact lacks this training scene')
        labels = results['gt_labels_3d']
        tensor_labels = isinstance(labels, torch.Tensor)
        labels_np = labels.detach().cpu().numpy() if tensor_labels else np.asarray(labels)
        classes = stage_spec(self.stage)['classes']
        remap(labels_np, classes, classes)  # Validate the stage label bounds; pipeline ordering establishes the space.
        boxes = results['gt_bboxes_3d']
        if len(boxes) != len(labels_np):
            raise ValueError('current boxes and labels differ in length')
        gt = torch.cat((boxes.gravity_center, boxes.tensor[:, 3:]), dim=1).cpu().numpy()
        selected = select_pseudo(self.payload['predictions'][key], gt,
                                 self.payload['teacher_context'], self.stage)
        count = len(selected['labels'])
        if count:
            pseudo = selected['boxes']
            if not boxes.with_yaw and pseudo.shape[1] == 7:
                pseudo = aabb_envelopes(pseudo)
            pseudo = torch.as_tensor(pseudo, dtype=boxes.tensor.dtype, device=boxes.tensor.device)
            if boxes.with_yaw and pseudo.shape[1] == 6:
                pseudo = torch.cat((pseudo, pseudo.new_zeros(count, 1)), dim=1)
            added = type(boxes)(pseudo, box_dim=pseudo.shape[1], with_yaw=boxes.with_yaw,
                                origin=(.5, .5, .5))
            results['gt_bboxes_3d'] = type(boxes).cat([boxes, added])
            merged = np.concatenate((labels_np, selected['labels']))
            results['gt_labels_3d'] = (torch.as_tensor(merged, device=labels.device)
                                       if tensor_labels else merged)
        results['cdcil_pseudo_count'] = count
        return results


def box_pseudo_pipeline(pipeline, merge_options, *, bbox_by_mask):
    """Insert after reference remapping, before all spatial augmentation."""
    if bbox_by_mask:
        raise ValueError('bbox_by_mask would overwrite pseudo boxes')
    pipeline = deepcopy(pipeline)
    indices = [i for i, step in enumerate(pipeline) if step['type'] == 'RemapToRevealedClasses']
    if len(indices) != 1 or any(s['type'] == 'CDCILMergePseudoBoxes' for s in pipeline):
        raise ValueError('pseudo pipeline requires exactly one reference remapping')
    i = indices[0]
    remapping = pipeline[i]
    spec = stage_spec(merge_options['stage'])
    if (remapping['stage'] != merge_options['stage']
            or remapping['dataset'] != spec['dataset']
            or remapping.get('label_visibility', 'all_current') != 'all_current'):
        raise ValueError('pseudo pipeline must preserve all current-domain GT')
    if i == 0 or pipeline[i-1]['type'] != 'LoadAnnotations3D_':
        raise ValueError('pseudo boxes must follow native box loading and remapping')
    if any(s['type'] in ('RandomFlip3D', 'GlobalRotScaleTrans', 'ElasticTransfrom') for s in pipeline[:i]):
        raise ValueError('native pseudo boxes must be merged before spatial augmentation')
    pipeline.insert(i+1, dict(type='CDCILMergePseudoBoxes', **merge_options))
    return pipeline

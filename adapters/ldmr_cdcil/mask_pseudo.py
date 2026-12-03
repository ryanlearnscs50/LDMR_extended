"""S3DIS pseudo boxes alongside unchanged reference mask supervision.

Raw boxes travel through the native flip/scale transforms in a temporary box
field. Packing moves them to a separate instance container. The model lets the
reference loss construct GT boxes/masks, adds pseudo-only distance assignments,
then invokes the reference query selector exactly once. No teacher network or
copied upstream loss is needed.
"""
from copy import deepcopy
from pathlib import Path
import numpy as np
import torch
from mmcv.transforms import BaseTransform
from mmengine.structures import InstanceData
from mmdet3d.registry import TRANSFORMS, MODELS
from mmdet3d.structures import DepthInstance3DBoxes
from unidet3d.formatting import Pack3DDetInputs_
from incremental.model import UniDet3DIncremental
from .contract import stage_spec
from .contexts import prediction_context
from .method_inference import select_pseudo
from .pseudo_artifact import load


@TRANSFORMS.register_module()
class CDCILLoadMaskPseudo(BaseTransform):
    def __init__(self, path, artifact_sha256, stage, expected_points, teacher_sha256,
                 allow_diagnostic=False, teacher_method='fine_tuning'):
        if stage != 3:
            raise ValueError('mask pseudo integration currently supports S3DIS stage3')
        self.payload = load(path, artifact_sha256, stage, expected_points,
                            teacher_sha256, allow_diagnostic=allow_diagnostic, teacher_method=teacher_method)

    def transform(self, results):
        from ldmr_unidet3d.dataset_pseudo import prediction_arrays
        if 'cdcil_pseudo_labels' in results or 'gt_bboxes_3d' in results:
            raise ValueError('mask pseudo expects an unmodified mask-only sample')
        key = str(Path(results['lidar_path']).resolve())
        if key not in self.payload['predictions']:
            raise ValueError('teacher artifact lacks this mask scene')
        boxes, labels, scores = prediction_arrays(self.payload['predictions'][key],
                                                  np.arange(len(stage_spec(2)['classes'])))
        if boxes.shape[1] == 7 and np.any(boxes[:, 6] != 0):
            raise ValueError('S3DIS teacher must emit native axis-aligned boxes')
        boxes = boxes[:, :6]
        results['gt_bboxes_3d'] = DepthInstance3DBoxes(torch.from_numpy(boxes), box_dim=6,
                                                      with_yaw=False, origin=(.5,.5,.5))
        results['cdcil_pseudo_labels'] = labels
        results['cdcil_pseudo_scores'] = scores
        return results


@TRANSFORMS.register_module()
class CDCILPackMaskPseudo(Pack3DDetInputs_):
    def pack_single_results(self, results):
        if 'gt_bboxes_3d' in self.keys:
            raise ValueError('pseudo boxes must not replace mask-derived GT boxes')
        pseudo = InstanceData(bboxes_3d=results.pop('gt_bboxes_3d'),
            labels_3d=torch.as_tensor(results.pop('cdcil_pseudo_labels')),
            scores_3d=torch.as_tensor(results.pop('cdcil_pseudo_scores')))
        packed = super().pack_single_results(results)
        packed['data_samples'].cdcil_pseudo_instances = pseudo
        return packed


def mask_pseudo_pipeline(pipeline, options):
    if options['stage'] != 3:
        raise ValueError('only the reference S3DIS stage is supported')
    result = deepcopy(pipeline)
    kinds = [s['type'] for s in result]
    if sum(kinds.count(k) for k in ('PointDetClassMappingS3DIS','DatasetReplayS3DISMapping')) != 1 or kinds.count('RemapToRevealedClasses') != 1:
        raise ValueError('mask pseudo requires the native S3DIS mapper and reference remapping')
    mapping = next(s for s in result if s['type']=='RemapToRevealedClasses')
    if mapping['stage'] != 3 or mapping['dataset'] != 's3dis' or mapping.get('label_visibility','all_current') != 'all_current':
        raise ValueError('preserve all current S3DIS supervision')
    if any(s['type']=='ElasticTransfrom' and s.get('p', 1) != -1 for s in result):
        raise ValueError('nonlinear elastic deformation cannot transport native pseudo boxes')
    if kinds[-1] != 'Pack3DDetInputs_' or kinds.count('LoadAnnotations3D_') != 1:
        raise ValueError('unexpected mask pipeline layout')
    i = kinds.index('LoadAnnotations3D_')
    if any(s['type'] in ('RandomFlip3D','GlobalRotScaleTrans') for s in result[:i]):
        raise ValueError('load native pseudo boxes before spatial augmentation')
    result.insert(i+1, dict(type='CDCILLoadMaskPseudo', **options))
    result[-1]['type'] = 'CDCILPackMaskPseudo'
    return result


@MODELS.register_module()
class CDCILMaskPseudoUniDet3D(UniDet3DIncremental):
    def __init__(self, *args, cdcil_stage=3, **kwargs):
        if cdcil_stage != 3:
            raise ValueError('mask pseudo model currently supports stage3')
        super().__init__(*args, **kwargs)
        self.cdcil_stage = cdcil_stage
        self.cdcil_teacher_context = prediction_context(cdcil_stage-1, ['s3dis'])

    def loss(self, batch_inputs_dict, batch_data_samples, **kwargs):
        # Reference loss mutates superpoint IDs and boxes; own its scratch data.
        samples = deepcopy(batch_data_samples)
        for i, sample in enumerate(samples):
            if 'cdcil_pseudo_instances' not in sample:
                continue
            name = self.get_dataset(sample.lidar_path)
            slot = self.decoder.datasets.index(name)
            if name != 's3dis' or not self.bbox_by_mask[slot] or self.target_by_distance[slot]:
                raise ValueError('mask pseudo requires unchanged native GT supervision flags')
            if (self.decoder.datasets_cls_idxs[slot] != list(range(len(stage_spec(3)['classes']))) + [-1]
                    or self.decoder.outs_cls[2].out_features != stage_spec(3)['head_rows']):
                raise ValueError('mask pseudo requires the current revealed decoder slice')
            if batch_inputs_dict.get('elastic_coords') is not None:
                shift = batch_inputs_dict['elastic_coords'][i].min(0)[0] * self.voxel_size
            else:
                shift = batch_inputs_dict['points'][i][:,:3].min(0)[0]
            pseudo = sample.cdcil_pseudo_instances
            boxes = pseudo.bboxes_3d
            pseudo.bboxes_3d = DepthInstance3DBoxes(
                torch.cat((boxes.gravity_center-shift, boxes.tensor[:,3:6]),1),
                with_yaw=False, box_dim=6, origin=(.5,.5,.5))
            sample.gt_instances_3d.cdcil_pseudo = pseudo
        return super().loss(batch_inputs_dict, samples, **kwargs)

    def _select_queries(self, x, gt_instances):
        for gt in gt_instances:
            if 'cdcil_pseudo' not in gt:
                continue
            pseudo = gt.pop('cdcil_pseudo')
            gt_boxes = torch.cat((gt.bboxes_3d.gravity_center, gt.bboxes_3d.tensor[:,3:]),1)
            raw = dict(boxes=torch.cat((pseudo.bboxes_3d.gravity_center,pseudo.bboxes_3d.tensor[:,3:6]),1).detach().cpu().numpy(),
                       labels=pseudo.labels_3d.detach().cpu().numpy(), scores=pseudo.scores_3d.detach().cpu().numpy())
            selected = select_pseudo(raw, gt_boxes.detach().cpu().numpy(), self.cdcil_teacher_context, self.cdcil_stage)
            if len(selected['labels']):
                boxes = DepthInstance3DBoxes(torch.as_tensor(selected['boxes'], device=gt_boxes.device, dtype=gt_boxes.dtype),
                                            box_dim=6, with_yaw=False, origin=(.5,.5,.5))
                masks = self.get_targets(gt.sp_centers, boxes, self.train_cfg.topk)
                # Retain every original box, label and native mask row verbatim.
                gt.bboxes_3d = DepthInstance3DBoxes.cat([gt.bboxes_3d, boxes])
                gt.labels_3d = torch.cat((gt.labels_3d, torch.as_tensor(selected['labels'],device=gt.labels_3d.device)))
                gt.sp_masks = torch.cat((gt.sp_masks, masks))
        return super()._select_queries(x, gt_instances)

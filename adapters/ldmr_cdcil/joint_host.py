"""Native joint detector with empty-scene distance target support."""
import torch
from mmdet3d.registry import MODELS
from unidet3d.unidet3d import UniDet3D


@MODELS.register_module()
class CDCILJointUniDet3D(UniDet3D):
    def get_targets(self, points, gt_bboxes, topk):
        # Retain negative scenes. The upstream matcher and classification loss
        # already support zero GT; only its distance reduction assumes boxes.
        if len(gt_bboxes) == 0:
            return points.new_zeros((0, len(points)), dtype=torch.bool)
        return super().get_targets(points, gt_bboxes, topk)

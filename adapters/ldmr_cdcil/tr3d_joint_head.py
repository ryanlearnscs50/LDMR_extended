"""Canonical joint loss columns; inference retains the full 99-class head."""
from torch import nn
from mmdet3d.models.builder import HEADS
from mmdet3d.models.dense_heads.tr3d_head import TR3DHead
from .joint_labels import canonical_loss_inputs


class CanonicalJointLoss(nn.Module):
    def __init__(self,loss):
        super().__init__();self.loss=loss;self.indices=None

    def forward(self,logits,targets,**kwargs):
        logits,targets=canonical_loss_inputs(logits,targets,self.indices)
        return self.loss(logits,targets,**kwargs)


@HEADS.register_module()
class CDCILTR3DJointHead(TR3DHead):
    def __init__(self,**kwargs):
        super().__init__(**kwargs)
        self.cls_loss=CanonicalJointLoss(self.cls_loss)

    def _loss_single(self,bbox_preds,cls_preds,points,gt_bboxes,gt_labels,img_meta):
        indices=img_meta.get('cdcil_joint_class_indices')
        # Validate even for empty targets, where the native loss is zero.
        canonical_loss_inputs(cls_preds[0],gt_labels,indices)
        self.cls_loss.indices=indices
        try:
            # Assignment still sees global labels and the native level mapping.
            return super()._loss_single(bbox_preds,cls_preds,points,gt_bboxes,gt_labels,img_meta)
        finally:self.cls_loss.indices=None

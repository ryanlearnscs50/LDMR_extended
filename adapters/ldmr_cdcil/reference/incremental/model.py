"""UniDet3D subclass for incremental training.

Identical to the shipped model except for ``predict_by_feat``, whose top-k
is capped at the number of candidates. ``loss`` is inherited unchanged from
``UniDet3D`` (``unidet3d/unidet3d.py:277``).

New continual-learning methods subclass ``UniDet3DIncremental``, register
the subclass, and pass its registry name to
``config_builders.build_stage_train_cfg(model_type=...)``. See
``incremental/methods/README.md``.
"""
import torch
import torch.nn.functional as F

from mmdet3d.registry import MODELS
from mmdet3d.structures import DepthInstance3DBoxes

from unidet3d.unidet3d import UniDet3D


@MODELS.register_module()
class UniDet3DIncremental(UniDet3D):

    def predict_by_feat(self, out, sp_pts_masks, points, datasets_names):
        """Same as UniDet3D.predict_by_feat (unidet3d/unidet3d.py:475) but
        the top-k selection is capped at the number of candidates: with a
        restricted class slice (reference-only eval of an unseen dataset)
        n_queries * n_classes can drop below test_cfg.topk_insts."""
        cls_preds = out['cls_preds'][0]
        pred_bboxes = out['bboxes'][0]
        sp_pts_mask = sp_pts_masks[0]
        point = points[0]
        dataset_name = datasets_names[0]

        scores = F.softmax(cls_preds, dim=-1)[:, :-1]
        num_classes = scores.shape[1]
        labels = torch.arange(
            num_classes,
            device=scores.device).unsqueeze(0).repeat(
                len(cls_preds), 1).flatten(0, 1)
        k = min(self.test_cfg.topk_insts, scores.numel())
        scores, topk_idx = scores.flatten(0, 1).topk(k, sorted=True)
        labels = labels[topk_idx]

        topk_idx = torch.div(topk_idx, num_classes, rounding_mode='floor')
        pred_bboxes = pred_bboxes[topk_idx]

        fast_nms = self.fast_nms[self.decoder.datasets.index(dataset_name)]
        iou_thr = self.test_cfg.iou_thr[self.decoder.datasets.index(
            dataset_name)]
        nms_bboxes, nms_scores, nms_labels = \
            self._single_scene_multiclass_nms(pred_bboxes, scores, labels,
                                              fast_nms, iou_thr)
        if not self.use_superpoints[
                self.decoder.datasets.index(dataset_name)]:
            return [(DepthInstance3DBoxes(
                nms_bboxes,
                with_yaw=nms_bboxes.shape[1] == 7,
                box_dim=nms_bboxes.shape[1],
                origin=(0.5, 0.5, 0.5)),
                nms_labels, nms_scores)]
        return self.trim_bboxes_by_superpoints(sp_pts_mask, point,
                                               nms_bboxes, nms_labels,
                                               nms_scores)


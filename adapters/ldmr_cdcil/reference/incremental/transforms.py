"""Pipeline transforms for dataset-incremental training.

All label remapping is name-based via the frozen manifest; positional label
spaces follow the joint config's class lists.
"""
import numpy as np
import torch
from mmcv.transforms import BaseTransform
from mmdet3d.registry import TRANSFORMS

from .manifest import get_manifest


@TRANSFORMS.register_module()
class RemapToRevealedClasses(BaseTransform):
    """Remap GT labels from the dataset's canonical space into the revealed
    unified slice sorted(C_k), applying the label-visibility switch.

    Must run after the transform that produces `gt_labels_3d`
    (`LoadAnnotations3D_` for box datasets, `PointDetClassMapping*` for
    ScanNet/S3DIS).

    Args:
        dataset (str): dataset name (manifest key).
        stage (int): 1-based stage index; target space is sorted(C_stage).
        label_visibility (str): 'all_current' (default; the setting of this
            repository) trains on every GT instance of the current dataset;
            'new_classes_only' drops instances whose unified class was already
            revealed before this stage (a stricter setting, not used here).
        manifest_path (str, optional): override the frozen manifest (tests).
    """

    def __init__(self, dataset, stage, label_visibility='all_current',
                 manifest_path=None):
        assert label_visibility in ('all_current', 'new_classes_only')
        m = get_manifest(manifest_path) if manifest_path else get_manifest()
        canonical = m.canonical(dataset)
        target = m.revealed(stage)
        target_idx = m.name_to_index(target)
        if label_visibility == 'new_classes_only':
            allowed = set(m.new_classes(stage))
        else:
            allowed = set(canonical)
        # canonical position -> target index, -1 = dropped
        self.lut = np.full(len(canonical), -1, dtype=np.int64)
        for i, name in enumerate(canonical):
            if name in allowed and name in target_idx:
                self.lut[i] = target_idx[name]
        self.dataset = dataset
        self.stage = stage
        self.label_visibility = label_visibility

    def transform(self, results):
        labels = results['gt_labels_3d']
        is_torch = isinstance(labels, torch.Tensor)
        lab_np = labels.cpu().numpy() if is_torch else np.asarray(labels)
        mapped = self.lut[lab_np]
        keep = mapped >= 0

        if not keep.all():
            keep_idx = np.where(keep)[0]
            if 'gt_bboxes_3d' in results:
                results['gt_bboxes_3d'] = results['gt_bboxes_3d'][keep_idx]
            if 'gt_sp_masks' in results:
                sp = results['gt_sp_masks']
                results['gt_sp_masks'] = sp[torch.from_numpy(keep)] \
                    if isinstance(sp, torch.Tensor) else sp[keep]
            if 'pts_instance_mask' in results:
                # renumber per-point instance ids to the kept row order
                pim = results['pts_instance_mask']
                pim_torch = isinstance(pim, torch.Tensor)
                pim_np = pim.cpu().numpy() if pim_torch else np.asarray(pim)
                row_map = np.full(len(keep), -1, dtype=pim_np.dtype)
                row_map[keep_idx] = np.arange(len(keep_idx),
                                              dtype=pim_np.dtype)
                pim_new = np.where(pim_np >= 0, row_map[pim_np], -1)
                results['pts_instance_mask'] = (
                    torch.from_numpy(pim_new) if pim_torch else pim_new)

        new_labels = mapped[keep]
        results['gt_labels_3d'] = (
            torch.from_numpy(new_labels).to(labels.device).long()
            if is_torch else new_labels.astype(np.int64))
        return results


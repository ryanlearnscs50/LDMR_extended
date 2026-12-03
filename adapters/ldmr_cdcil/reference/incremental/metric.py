"""Stage-aware indoor metric.

Predictions from an incremental model live in a *target* class space per
dataset (e.g. sorted(C_k) for the current dataset during in-training
validation, or a revealed-subset restriction for reference-only evaluation of
unseen datasets). GT eval annotations always live in the dataset's canonical
space. This metric remaps GT labels canonical -> target by class name (boxes
of classes outside the target space are dropped from GT), then runs the
shipped indoor_eval. When target == canonical the numbers are identical to
IndoorMetric_.

Output keys are flattened to scalars ('scannet/mAP_0.50', ...) so mmengine
logging / save_best work.
"""
import numpy as np
from mmengine.logging import MMLogger

from mmdet3d.registry import METRICS
from mmdet3d.structures import get_box_type

from unidet3d.indoor_eval import indoor_eval
from unidet3d.indoor_metric import IndoorMetric_


@METRICS.register_module()
class IndoorMetricIncremental(IndoorMetric_):
    """Args:
        datasets (List[str]): dataset names (path components).
        datasets_classes (List[List[str]]): target class list per dataset —
            the space the model's predictions use for that dataset.
        datasets_canonical_classes (List[List[str]]): canonical class list per
            dataset — the space GT eval annotations use.
    """

    def __init__(self, datasets, datasets_classes, datasets_canonical_classes,
                 **kwargs):
        super().__init__(datasets=datasets, datasets_classes=datasets_classes,
                         **kwargs)
        assert len(datasets_canonical_classes) == len(datasets)
        self.datasets_canonical_classes = datasets_canonical_classes
        self.gt_luts = []
        for target, canonical in zip(datasets_classes,
                                     datasets_canonical_classes):
            tgt_idx = {c: i for i, c in enumerate(target)}
            self.gt_luts.append(np.array(
                [tgt_idx.get(c, -1) for c in canonical], dtype=np.int64))

    def _remap_and_partition(self, results):
        """Split results per dataset, remapping GT canonical -> target.

        Shared by IndoorMetricPooled and protocol/score.py.
        """
        ann_infos = [[] for _ in self.datasets]
        pred_results = [[] for _ in self.datasets]

        for eval_ann, single_pred in results:
            idx = self.datasets.index(single_pred['dataset'])
            lut = self.gt_luts[idx]
            gt_labels = np.asarray(eval_ann['gt_labels_3d'])
            mapped = lut[gt_labels] if len(gt_labels) else gt_labels
            keep = np.where(mapped >= 0)[0]
            remapped_ann = dict(eval_ann)
            remapped_ann['gt_bboxes_3d'] = eval_ann['gt_bboxes_3d'][keep]
            remapped_ann['gt_labels_3d'] = mapped[keep]
            ann_infos[idx].append(remapped_ann)
            pred_results[idx].append(single_pred)
        return ann_infos, pred_results

    def _per_dataset_metrics(self, ann_infos, pred_results, box_mode_3d,
                             logger):
        ret_dict = {}
        for i, name in enumerate(self.datasets):
            if len(ann_infos[i]) == 0:
                continue
            ds_ret = indoor_eval(
                ann_infos[i],
                pred_results[i],
                self.iou_thr,
                self.datasets_classes[i],
                logger=logger,
                box_mode_3d=box_mode_3d)
            for k, v in ds_ret.items():
                ret_dict[f'{name}/{k}'] = v
        return ret_dict

    def compute_metrics(self, results):
        logger = MMLogger.get_current_instance()
        ann_infos, pred_results = self._remap_and_partition(results)

        box_type_3d, box_mode_3d = get_box_type(
            self.dataset_meta.get('box_type_3d', 'depth'))

        return self._per_dataset_metrics(ann_infos, pred_results, box_mode_3d,
                                         logger)


@METRICS.register_module()
class IndoorMetricPooled(IndoorMetricIncremental):
    """The reported readout: pooled, all-class, no dataset identity at test.

    The model scores every validation scene of every seen dataset into one
    shared vocabulary ``sorted(C_k)`` (``build_eval_cfg(task_id_mode=
    'unified', pooled=True)``), and all scenes are concatenated into a
    *single* ``indoor_eval`` call instead of one per dataset, so a class
    competes across domains and a cross-domain false positive costs AP.
    Per-dataset keys are emitted unchanged alongside the pooled ones.

    Emitted under the ``pooled/`` prefix: ``mAP_*`` (= ``macro_mAP_*``),
    ``micro_mAP_*``, ``mAR_*`` / ``macro_mAR_*`` / ``micro_mAR_*``,
    ``per_class`` (AP / recall / GT count / prediction count per class, so any
    other weighting is recomputable offline), ``n_classes_scored``,
    ``n_gt_boxes``.

    Definitions:

    * **macro** (the conventional mAP and the headline number) = unweighted
      mean of per-class AP over classes with **>= 1 pooled GT box**. At stage
      6 of Order 1 that is 96 of 99 classes (``file folder``, ``rack``,
      ``stapler`` have zero val GT); 65.6 % of its weight is on classes first
      revealed at stage 6.
    * **micro** = ``sum_c n_c AP_c / sum_c n_c`` with ``n_c`` the pooled val
      GT-box count; 76.8 % of its weight is on stage-1 classes. A retention
      diagnostic, not mAP in the benchmark sense.

    The class count comes from GT, not from ``indoor_eval``'s output:
    ``indoor_eval`` seeds an entry for every *predicted* label
    (``indoor_eval.py:244-247``), so a zero-GT class that is merely predicted
    would otherwise be counted. Such classes get NaN AP, which is written as
    ``None`` and excluded from every aggregate.

    Pooling mixes, inside one class's ranked list, true positives matched by
    rotated IoU (ARKitScenes) and by axis-aligned IoU (everything else), and
    it makes cross-domain score calibration part of the metric. Each scene
    comes from exactly one dataset, so per-scene box types stay homogeneous.
    """

    def __init__(self, datasets, datasets_classes, datasets_canonical_classes,
                 **kwargs):
        super().__init__(datasets=datasets, datasets_classes=datasets_classes,
                         datasets_canonical_classes=datasets_canonical_classes,
                         **kwargs)
        # Pooling is only meaningful when every dataset scores into ONE label
        # space. build_eval_cfg(task_id_mode='unified') guarantees this; the
        # assert is here so a hand-written config cannot silently pool six
        # different vocabularies into one ranked list.
        first = list(datasets_classes[0])
        for name, cl in zip(datasets, datasets_classes):
            assert list(cl) == first, (
                f'IndoorMetricPooled requires one shared target vocabulary; '
                f'{name} differs from {datasets[0]}')
        self.pooled_classes = first

    # -- helpers ---------------------------------------------------------
    @staticmethod
    def _jsonable(x):
        """NaN/inf -> None; numpy scalar -> python float."""
        if x is None:
            return None
        x = float(x)
        return None if (np.isnan(x) or np.isinf(x)) else x

    def _pooled_block(self, anns, preds, classes, box_mode_3d, logger,
                      prefix='pooled'):
        n_cls = len(classes)
        n_gt = np.zeros(n_cls, dtype=np.int64)
        for a in anns:
            lbl = np.asarray(a['gt_labels_3d'], dtype=np.int64)
            if len(lbl):
                n_gt += np.bincount(lbl, minlength=n_cls)
        n_pred = np.zeros(n_cls, dtype=np.int64)
        for p in preds:
            lbl = np.asarray(p['labels_3d'], dtype=np.int64)
            if len(lbl):
                n_pred += np.bincount(lbl, minlength=n_cls)

        raw = indoor_eval(anns, preds, self.iou_thr, classes, logger=logger,
                          box_mode_3d=box_mode_3d)

        scored = n_gt >= 1
        out = {f'{prefix}/n_classes_total': int(n_cls),
               f'{prefix}/n_classes_scored': int(scored.sum()),
               f'{prefix}/n_gt_boxes': int(n_gt.sum()),
               f'{prefix}/n_pred_boxes': int(n_pred.sum()),
               f'{prefix}/n_classes_predicted_zero_gt':
                   int((~scored & (n_pred > 0)).sum()),
               f'{prefix}/n_scenes': int(len(anns))}

        rows = {c: dict(index=i, n_gt=int(n_gt[i]), n_pred=int(n_pred[i]))
                for i, c in enumerate(classes)}
        for thr in self.iou_thr:
            t = f'{thr:.2f}'
            ap = np.array([raw.get(f'{c}_AP_{t}', np.nan) for c in classes],
                          dtype=np.float64)
            rc = np.array([raw.get(f'{c}_rec_{t}', np.nan) for c in classes],
                          dtype=np.float64)
            for i, c in enumerate(classes):
                rows[c][f'AP_{t}'] = self._jsonable(ap[i])
                rows[c][f'rec_{t}'] = self._jsonable(rc[i])
            # every class with >=1 GT box gets a real AP (0.0 when nothing
            # was predicted for it — see eval_map_recall's else branch), so a
            # NaN inside `scored` means indoor_eval and our GT count disagree.
            bad = int((scored & np.isnan(ap)).sum())
            if bad:
                logger.warning(
                    f'[{prefix}] {bad} class(es) with pooled GT boxes have '
                    f'NaN AP@{t} — GT count and indoor_eval disagree')
            out[f'{prefix}/n_scored_nan_{t}'] = bad
            use = scored & ~np.isnan(ap)
            w = n_gt[use].astype(np.float64)
            out[f'{prefix}/macro_mAP_{t}'] = self._jsonable(
                ap[use].mean() if use.any() else np.nan)
            out[f'{prefix}/micro_mAP_{t}'] = self._jsonable(
                (w * ap[use]).sum() / w.sum() if w.sum() else np.nan)
            # conventional indoor-detection mAP under its conventional name:
            # the unweighted mean of per-class AP, i.e. exactly `macro`
            out[f'{prefix}/mAP_{t}'] = out[f'{prefix}/macro_mAP_{t}']
            user = scored & ~np.isnan(rc)
            wr = n_gt[user].astype(np.float64)
            out[f'{prefix}/macro_mAR_{t}'] = self._jsonable(
                rc[user].mean() if user.any() else np.nan)
            out[f'{prefix}/micro_mAR_{t}'] = self._jsonable(
                (wr * rc[user]).sum() / wr.sum() if wr.sum() else np.nan)
            out[f'{prefix}/mAR_{t}'] = out[f'{prefix}/macro_mAR_{t}']
            # indoor_eval's own nanmean over gt.keys(); must equal macro
            out[f'{prefix}/indoor_eval_mAP_{t}'] = self._jsonable(
                raw.get(f'mAP_{t}'))
            out[f'{prefix}/indoor_eval_mAR_{t}'] = self._jsonable(
                raw.get(f'mAR_{t}'))
        out[f'{prefix}/per_class'] = rows
        return out

    # -- entry point ------------------------------------------------------
    def compute_metrics(self, results):
        logger = MMLogger.get_current_instance()
        ann_infos, pred_results = self._remap_and_partition(results)
        box_type_3d, box_mode_3d = get_box_type(
            self.dataset_meta.get('box_type_3d', 'depth'))

        ret_dict = self._per_dataset_metrics(ann_infos, pred_results,
                                             box_mode_3d, logger)

        anns = [a for per in ann_infos for a in per]
        preds = [p for per in pred_results for p in per]
        ret_dict.update(self._pooled_block(anns, preds, self.pooled_classes,
                                           box_mode_3d, logger, 'pooled'))
        return ret_dict


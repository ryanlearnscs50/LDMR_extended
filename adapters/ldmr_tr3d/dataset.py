"""Dataset increments over native UniDet3D annotations with original TR3D."""
from copy import deepcopy
import pickle

import numpy as np
import torch
from mmdet3d.core.bbox import DepthInstance3DBoxes
from mmdet3d.core.evaluation import indoor_eval
from mmdet3d.datasets.builder import DATASETS, PIPELINES
from mmdet3d.datasets.custom_3d import Custom3DDataset
from mmdet3d.datasets.pipelines.loading import NormalizePointsColor

from ldmr_unidet3d.dataset_protocol import DatasetIncrementalProtocol


@PIPELINES.register_module()
class NormalizeNativeDatasetColor(NormalizePointsColor):
    """ARKitScenes exports already use unit RGB. Other exports use byte RGB."""
    def __call__(self, results):
        if results['native_dataset'] == 'arkitscenes':
            return results
        return super().__call__(results)


@DATASETS.register_module()
class DatasetIncremental3DDataset(Custom3DDataset):
    """Global training labels, native per-domain evaluation and GT geometry."""
    def __init__(self, ann_files, pipeline, classes, test_mode=False, max_scenes=None,
                 pseudo_path=None, pseudo_stage=None, teacher_sha256=None,
                 pseudo_sha256=None, **kwargs):
        self.ann_files = list(ann_files)
        self.protocol = None
        self.pseudo = None
        if max_scenes is not None and (type(max_scenes) is not int or max_scenes < 1):
            raise ValueError('max_scenes must be a positive diagnostic limit')
        self.max_scenes = max_scenes
        super().__init__(data_root='', ann_file='__memory__', pipeline=pipeline,
            classes=classes, box_type_3d='Depth', test_mode=test_mode,
            modality=dict(use_lidar=True, use_camera=False), **kwargs)
        if pseudo_path:
            from ldmr_unidet3d.dataset_pseudo import load_dataset_pseudo
            if test_mode:
                raise ValueError('evaluation/inference datasets cannot attach pseudo GT')
            self.pseudo = load_dataset_pseudo(pseudo_path, self.protocol, pseudo_stage,
                teacher_sha256, artifact_sha256=pseudo_sha256, teacher_backbone='TR3D')
            current = self.protocol.current_dataset(pseudo_stage)
            if any(r['dataset'] != current for r in self.data_infos):
                raise ValueError('TR3D pseudo training must contain only its current domain')
            if not {r['lidar_points']['lidar_path'] for r in self.data_infos} <= set(self.pseudo['predictions']):
                raise ValueError('TR3D pseudo artifact is missing current training scenes')
        elif any(v is not None for v in (pseudo_stage, teacher_sha256, pseudo_sha256)):
            raise ValueError('TR3D pseudo metadata requires an artifact')

    def load_annotations(self, ann_file):
        records = []
        for path in self.ann_files:
            with open(path, 'rb') as stream:
                payload = pickle.load(stream)
            protocol = DatasetIncrementalProtocol(payload['dataset_classes'])
            if (payload.get('format_version') != 1 or payload.get('protocol_id') != protocol.identity
                    or tuple(payload['global_classes']) != tuple(self.CLASSES)
                    or (self.protocol and self.protocol.identity != protocol.identity)):
                raise ValueError('TR3D native export protocol/class mismatch')
            self.protocol = protocol
            records.extend(payload['records'][:self.max_scenes])
        if not records or len({r['sample_idx'] for r in records}) != len(records):
            raise ValueError('empty or duplicated dataset-incremental scenes')
        return records

    def get_ann_info(self, index):
        info = self.data_infos[index]
        ann = info['annos']
        boxes = np.asarray(ann['gt_boxes_upright_depth'], dtype=np.float32)
        labels = np.asarray(ann['class'], dtype=np.int64)
        if (boxes.ndim != 2 or boxes.shape[1] not in (6, 7) or labels.shape != (len(boxes),)
                or not np.isfinite(boxes).all() or np.any(labels < 0)
                or np.any(labels >= len(self.CLASSES))):
            raise ValueError('invalid exported native targets')
        pseudo_count = 0
        if (self.pseudo is not None
                and info['dataset'] == self.protocol.current_dataset(self.pseudo['stage'])):
            from ldmr_unidet3d.dataset_pseudo import select_dataset_pseudo
            path = info['lidar_points']['lidar_path']
            selected = select_dataset_pseudo(self.pseudo['predictions'][path], boxes,
                self.pseudo['eligible_global_ids'], self.pseudo['policy'])
            extra = selected['boxes']
            if boxes.shape[1] == 6:
                boxes = np.column_stack((boxes, np.zeros(len(boxes), dtype=np.float32)))
            if extra.shape[1] == 6:
                extra = np.column_stack((extra, np.zeros(len(extra), dtype=np.float32)))
            boxes = np.concatenate((boxes, extra), axis=0)
            labels = np.concatenate((labels, selected['labels']))
            pseudo_count = len(extra)
        if boxes.shape[1] == 6:
            boxes = np.column_stack((boxes, np.zeros(len(boxes), dtype=np.float32)))
        return dict(gt_bboxes_3d=DepthInstance3DBoxes(boxes, box_dim=7,
            with_yaw=True, origin=(.5, .5, .5)), gt_labels_3d=labels.copy(),
            axis_align_matrix=ann['axis_align_matrix'].copy(), dataset_pseudo_count=pseudo_count)

    def get_data_info(self, index):
        result = super().get_data_info(index)
        if result is not None:
            result['native_dataset'] = self.data_infos[index]['dataset']
            # GlobalAlignment needs this even during inference. It transforms
            # points only; native exported boxes are already in their GT frame.
            result.setdefault('ann_info', dict(axis_align_matrix=
                self.data_infos[index]['annos']['axis_align_matrix'].copy()))
        return result

    def evaluate(self, results, metric=None, iou_thr=(.25, .5), logger=None, **kwargs):
        if len(results) != len(self.data_infos):
            raise ValueError('TR3D results do not cover the exact dataset split')
        metrics = {}
        for dataset in dict.fromkeys(r['dataset'] for r in self.data_infos):
            native = self.protocol.classes[dataset]
            mapping = {g: i for i, g in enumerate(self.protocol.local_to_global[dataset])}
            gt, predictions = [], []
            for info, result in zip(self.data_infos, results):
                if info['dataset'] != dataset:
                    continue
                ann = deepcopy(info['annos'])
                ann['class'] = np.asarray([mapping[int(i)] for i in ann['class']], dtype=np.int64)
                gt.append(ann)
                labels = result['labels_3d']
                keep = torch.tensor([int(i) in mapping for i in labels], dtype=torch.bool,
                                    device=labels.device)
                predictions.append(dict(boxes_3d=result['boxes_3d'][keep],
                    labels_3d=labels.new_tensor([mapping[int(i)] for i in labels[keep]]),
                    scores_3d=result['scores_3d'][keep]))
            values = indoor_eval(gt, predictions, iou_thr, dict(enumerate(native)),
                logger=logger, box_type_3d=self.box_type_3d, box_mode_3d=self.box_mode_3d)
            # Some native validation vocabularies contain classes with no GT
            # (for example ScanNet++). UniDet3D uses nanmean for its published
            # per-dataset AP; retain that denominator in this bridge only.
            for threshold in iou_thr:
                suffix = f'_AP_{threshold:.2f}'
                ap = [v for k, v in values.items() if k.endswith(suffix)]
                if ap:
                    values[f'mAP_{threshold:.2f}'] = float(np.nanmean(ap))
            metrics.update({dataset + '/' + key: value for key, value in values.items()})
        return metrics

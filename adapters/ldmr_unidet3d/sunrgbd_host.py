"""Explicit SUN40 registrations in the isolated UniDet3D runtime."""
import numpy as np
from mmcv.transforms import BaseTransform
from mmdet3d.datasets import Det3DDataset
from mmdet3d.registry import DATASETS, MODELS, METRICS, TRANSFORMS
from mmdet3d.structures import DepthInstance3DBoxes

from . import rotated_diou  # Register the SUN loss for model builds during stage expansion.
from .host import LDMRUniDet3D, LDMRIndoorMetric
from .sunrgbd import SunRGBD40Protocol


@DATASETS.register_module()
class LDMRSUNRGBDDataset(Det3DDataset):
    METAINFO = dict(classes=SunRGBD40Protocol().names)

    def parse_data_info(self, info):
        if info.get('ldmr_semantic_space') != 'sunrgbd40_boxes':
            raise ValueError('SUN adapter requires prepared rotated-box records')
        info['ldmr_scene_id'] = str(info['sample_idx'])
        # Serialized host manifests use lists; GlobalAlignment requires an
        # ndarray, as provided by the native ScanNet dataset's parser.
        alignment = np.asarray(info['axis_align_matrix'], dtype=np.float32)
        if alignment.shape != (4, 4) or not np.array_equal(alignment, np.eye(4)):
            raise ValueError('SUN upright-depth geometry requires identity alignment')
        info['axis_align_matrix'] = alignment
        return super().parse_data_info(info)

    def parse_ann_info(self, info):
        rows = info['instances']
        boxes = np.asarray([r['bbox_3d'] for r in rows],np.float32).reshape(-1,7)
        labels = np.asarray([r['bbox_label_3d'] for r in rows],np.int64)
        return dict(gt_bboxes_3d=DepthInstance3DBoxes(boxes,box_dim=7,with_yaw=True,
                    origin=(.5,.5,.5)),gt_labels_3d=labels)


@MODELS.register_module()
class LDMRSUNUniDet3D(LDMRUniDet3D):
    def get_dataset(self, lidar_path):
        if self.decoder.datasets != ['sunrgbd']:
            raise ValueError('SUN model requires its explicit single dataset identity')
        return 'sunrgbd'


@METRICS.register_module()
class LDMRSUNIndoorMetric(LDMRIndoorMetric):
    def process(self, data_batch, data_samples):
        if self.vis_dir is not None:
            return super().process(data_batch, data_samples)

        for sample in data_samples:
            annotation = sample['eval_ann_info']
            # The loader may share GT box storage through a file descriptor.
            # Own the small scoring inputs for the duration of the evaluation.
            truth = dict(gt_bboxes_3d=annotation['gt_bboxes_3d'].to('cpu').clone(),
                         gt_labels_3d=np.array(annotation['gt_labels_3d'], copy=True))
            prediction = sample['pred_instances_3d']
            stored = {key: prediction[key].to('cpu').clone()
                      for key in ('bboxes_3d', 'scores_3d', 'labels_3d')}
            stored['dataset'] = self.get_dataset(sample['lidar_path'])
            self.results.append((truth, stored))

    def get_dataset(self, lidar_path):
        if self.datasets != ['sunrgbd']:
            raise ValueError('SUN evaluator requires its explicit dataset identity')
        return 'sunrgbd'


@TRANSFORMS.register_module()
class LDMRSUNInsertObjects(BaseTransform):
    """Insert box-supervised SUN crops before joint geometric augmentation."""

    def __init__(self, bank_path, stage, stage_setting, voxel_size, random_yaw,
                 max_exemplars, probability, sampling_policy, max_attempts,
                 floor_percentile, preserve_source_height, collision_iou, placement_jitter):
        from .objects import load_crops
        protocol = SunRGBD40Protocol(stage_setting)
        self.protocol_id = protocol.identity
        self.buckets = {}
        for crop in load_crops(bank_path, protocol, stage - 1):
            self.buckets.setdefault(crop['class_id'], []).append(crop)
        if sampling_policy != 'class_uniform':
            raise ValueError('SUN object replay uses class-uniform draws')
        self.voxel_size = voxel_size
        self.random_yaw = random_yaw
        self.max_exemplars = max_exemplars
        self.probability = probability
        self.max_attempts = max_attempts
        self.floor_percentile = floor_percentile
        self.preserve_source_height = preserve_source_height
        self.collision_iou = collision_iou
        self.placement_jitter = placement_jitter

    def transform(self, results):
        from .sunrgbd import centered_aabb, voxel_groups
        if (results.get('ldmr_protocol_id') != self.protocol_id or results.get('is_replay')
                or 'ldmr_inserted_count' in results):
            raise ValueError('SUN object replay requires a natural scene in the same protocol')
        results['ldmr_inserted_count'] = 0
        if not self.buckets or np.random.random() >= self.probability:
            return results
        points = results['points']
        xyzrgb = points.tensor.cpu().numpy()
        if not len(xyzrgb):
            return results
        boxes = results['gt_bboxes_3d']
        occupied = centered_aabb(np.column_stack((boxes.gravity_center.numpy(), boxes.tensor[:, 3:7].numpy())))
        lo, hi = xyzrgb[:, :2].min(0), xyzrgb[:, :2].max(0)
        floor = np.percentile(xyzrgb[:, 2], self.floor_percentile)
        additions, labels, targets = [], [], []
        classes = list(self.buckets)
        for _ in range(self.max_exemplars):
            label = np.random.choice(classes)
            bucket = self.buckets[label]
            crop = bucket[np.random.randint(len(bucket))]
            box = crop['bbox'].copy()
            if self.random_yaw:
                box[6] += np.random.uniform(-np.pi, np.pi)
            extent = centered_aabb(box[None])[0, 3:]
            low, high = lo + extent[:2] / 2, hi - extent[:2] / 2
            if np.any(low > high):
                continue
            box[2] = floor + box[5] / 2
            if self.preserve_source_height:
                box[2] += crop['source_floor_offset']
            for _ in range(self.max_attempts):
                xy = np.random.uniform(low, high)
                xy += np.random.uniform(-self.placement_jitter, self.placement_jitter, 2)
                box[:2] = np.clip(xy, low, high)
                overlap = np.minimum(box[:3] + extent / 2, occupied[:, :3] + occupied[:, 3:] / 2
                    ) - np.maximum(box[:3] - extent / 2, occupied[:, :3] - occupied[:, 3:] / 2)
                intersection = np.maximum(overlap, 0).prod(1)
                union = extent.prod() + occupied[:, 3:].prod(1) - intersection
                if np.any(intersection > self.collision_iou * union):
                    continue
                occupied = np.vstack((occupied, np.r_[box[:3], extent]))
                placed = crop['points'].copy()
                c, s = np.cos(box[6]), np.sin(box[6])
                placed[:, :2] = placed[:, :2] @ np.array([[c, s], [-s, c]])
                placed[:, :3] += box[:3]
                additions.append(placed)
                labels.append(label)
                box[2] -= box[5] / 2  # host stores bottom-centred boxes
                targets.append(box)
                break
        if labels:
            combined = np.concatenate([xyzrgb, *additions])
            results['points'] = points.new_point(combined)
            results['sp_pts_mask'] = voxel_groups(combined, self.voxel_size)
            results['gt_labels_3d'] = np.concatenate((results['gt_labels_3d'], labels))
            results['gt_bboxes_3d'] = boxes.new_box(np.vstack((boxes.tensor.numpy(), targets)))
            results['ldmr_inserted_count'] = len(labels)
        return results

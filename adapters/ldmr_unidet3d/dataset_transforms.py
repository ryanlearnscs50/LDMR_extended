"""Small native-pipeline additions for dataset pseudo supervision."""
import numpy as np
import torch
from mmcv.transforms import BaseTransform
from mmdet3d.registry import TRANSFORMS
from mmdet3d.structures import DepthInstance3DBoxes

from .dataset_protocol import DatasetIncrementalProtocol
from .dataset_pseudo import (load_dataset_pseudo, select_dataset_pseudo,
                             training_classes)


@TRANSFORMS.register_module()
class DatasetBoxesFromMasks(BaseTransform):
    """Native min/max box construction, before affine box augmentation.

    The preceding original PointDetClassMapping* supplies compact instances and
    native GT labels. Distance assignment then accepts both real and pseudo GT.
    """
    def transform(self, results):
        points = results['points'].tensor[:, :3]
        instance = np.asarray(results['pts_instance_mask'])
        boxes = []
        for label_row in range(len(results['gt_labels_3d'])):
            member = torch.as_tensor(instance == label_row, device=points.device)
            if not member.any():
                raise ValueError('native mask/GT label rows do not align')
            lo, hi = points[member].min(0).values, points[member].max(0).values
            boxes.append(torch.cat(((hi + lo) / 2, hi - lo)))
        tensor = torch.stack(boxes) if boxes else points.new_zeros((0, 6))
        results['gt_bboxes_3d'] = DepthInstance3DBoxes(
            tensor, box_dim=6, with_yaw=False, origin=(.5, .5, .5))
        return results


@TRANSFORMS.register_module()
class DatasetMergePseudoBoxes(BaseTransform):
    """Original LDMR filtering, joined before native flip/rotation/scale."""
    def __init__(self, path, classes, stage, teacher_sha256, artifact_sha256):
        self.protocol = DatasetIncrementalProtocol(classes)
        self.stage = stage
        self.payload = load_dataset_pseudo(path, self.protocol, stage,
            teacher_sha256, artifact_sha256, verify_inputs=False)
        current = self.protocol.current_dataset(stage)
        self.labels = training_classes(self.protocol, stage, current)
        self.global_to_training = {self.protocol.global_classes.index(name): index
                                   for index, name in enumerate(self.labels)}

    def transform(self, results):
        from pathlib import Path
        if 'dataset_pseudo_count' in results:
            raise ValueError('dataset pseudo targets merged twice')
        key = str(Path(results['lidar_path']).absolute())
        if key not in self.payload['predictions']:
            raise ValueError('dataset teacher artifact lacks this scene')
        boxes = results['gt_bboxes_3d']
        gt = torch.cat((boxes.gravity_center, boxes.tensor[:, 3:]), dim=1).cpu().numpy()
        selected = select_dataset_pseudo(self.payload['predictions'][key], gt,
            self.protocol.pseudo_classes(self.stage), self.payload['policy'])
        count = len(selected['boxes'])
        results['dataset_pseudo_count'] = count
        if count:
            pseudo = torch.as_tensor(selected['boxes'], dtype=boxes.tensor.dtype,
                                     device=boxes.tensor.device)
            if boxes.with_yaw and pseudo.shape[1] == 6:
                pseudo = torch.cat((pseudo, pseudo.new_zeros((count, 1))), dim=1)
            elif not boxes.with_yaw and pseudo.shape[1] == 7:
                from .dataset_pseudo import aabb_envelopes
                pseudo = torch.as_tensor(aabb_envelopes(selected['boxes']),
                    dtype=boxes.tensor.dtype, device=boxes.tensor.device)
            added = type(boxes)(pseudo, box_dim=pseudo.shape[1], with_yaw=boxes.with_yaw,
                                origin=(.5, .5, .5))
            results['gt_bboxes_3d'] = type(boxes).cat([boxes, added])
            labels = np.asarray([self.global_to_training[int(i)] for i in selected['labels']], dtype=np.int64)
            results['gt_labels_3d'] = np.concatenate((results['gt_labels_3d'], labels))
        return results


@TRANSFORMS.register_module()
class DatasetReplayS3DISMapping(BaseTransform):
    """Preserve empty S3DIS replay seats; delegate nonempty mapping unchanged."""
    def __init__(self, classes):
        from unidet3d.transforms_3d import PointDetClassMappingS3DIS
        self.classes = classes
        self.native = PointDetClassMappingS3DIS(classes)

    def transform(self, results):
        instances = torch.as_tensor(results['pts_instance_mask'])
        semantics = torch.as_tensor(results['pts_semantic_mask'])
        labels = torch.stack([semantics[instances == i][0]
                              for i in torch.unique(instances)])
        if torch.isin(labels, labels.new_tensor(self.classes)).any():
            return self.native(results)
        # The upstream scatter/argmax path assumes at least one target.
        # Keep all points and superpoints as a background-only scene instead.
        superpoints = np.asarray(results['sp_pts_mask'])
        results['gt_labels_3d'] = labels.new_empty((0,))
        results['gt_sp_masks'] = torch.zeros(
            (0, int(superpoints.max()) + 1), dtype=torch.bool)
        results['pts_instance_mask'] = np.full(len(instances), -1, dtype=np.int64)
        return results


@TRANSFORMS.register_module()
class DatasetInsertObjects(BaseTransform):
    """Place stored old-domain objects in a current native training scene.

    Box pipelines supervise the transported annotation. S3DIS mask pipelines
    allocate each box crop an instance and a superpoint after native remapping.
    The detector then derives its mask-supervised box from the pasted points.
    """
    def __init__(self, bank, stage, class_names, target_domain, mask_targets=False, protocol_id=None):
        from .dataset_objects import load_bank
        from .dataset_protocol import DATASET_ORDER
        if not 2 <= stage <= len(DATASET_ORDER) or target_domain != DATASET_ORDER[stage - 1]:
            raise ValueError('object replay requires the current domain at stage 2 or later')
        saved = load_bank(bank, stage - 1)
        if protocol_id is not None and saved['protocol_id'] != protocol_id:
            raise ValueError('object bank belongs to a different dataset protocol')
        self.crops = saved['crops']
        self.classes = tuple(class_names)
        if (len(set(self.classes)) != len(self.classes)
                or any(c['class_name'] not in self.classes for c in self.crops)):
            raise ValueError('object replay labels differ from the current training projection')
        self.target_domain = target_domain
        self.mask_targets = mask_targets

    def transform(self, results):
        from .dataset_objects import place_objects
        from .dataset_pseudo import aabb_envelopes
        if 'dataset_inserted_count' in results:
            raise ValueError('object replay already applied')
        points = results['points']
        labels = results['gt_labels_3d']
        boxes = results['gt_bboxes_3d']
        occupied = torch.cat((boxes.gravity_center, boxes.tensor[:, 3:]), dim=1).numpy()
        if self.mask_targets:
            # Raw S3DIS teacher proposals are filtered against the final natural
            # and inserted GT at loss time. Only native GT is occupied here.
            natural = DatasetBoxesFromMasks().transform(dict(results))['gt_bboxes_3d']
            occupied = torch.cat((natural.gravity_center, natural.tensor[:, 3:6]), dim=1).numpy()
        additions = place_objects(points.tensor.numpy(), occupied, self.crops, self.classes,
                                  target_domain=self.target_domain)
        results['dataset_inserted_count'] = len(additions)
        if not additions:
            return results
        rows, targets, indices = zip(*additions)
        results['points'] = points.new_point(np.concatenate((points.tensor.numpy(), *rows)))
        groups = np.asarray(results['sp_pts_mask'])
        first_group = int(groups.max()) + 1
        lengths = [len(row) for row in rows]
        results['sp_pts_mask'] = np.r_[groups, np.repeat(np.arange(len(rows)) + first_group, lengths)]
        if torch.is_tensor(labels):
            results['gt_labels_3d'] = torch.cat((labels, labels.new_tensor(indices)))
        else:
            results['gt_labels_3d'] = np.r_[labels, np.asarray(indices, dtype=np.int64)]
        if self.mask_targets:
            masks = results['gt_sp_masks']
            if masks.shape != (len(labels), first_group):
                raise ValueError('native instance/superpoint mapping is inconsistent')
            results['gt_sp_masks'] = torch.block_diag(
                masks, torch.eye(len(rows), dtype=masks.dtype, device=masks.device))
            results['pts_instance_mask'] = np.r_[results['pts_instance_mask'],
                np.repeat(np.arange(len(rows)) + len(labels), lengths)]
            if 'pts_semantic_mask' in results:
                results['pts_semantic_mask'] = np.r_[results['pts_semantic_mask'],
                    np.full(sum(lengths), -1, dtype=np.int64)]
        else:
            targets = np.stack(targets)
            if not boxes.with_yaw:
                targets = aabb_envelopes(targets)
            appended = type(boxes)(targets, box_dim=targets.shape[1],
                                   with_yaw=boxes.with_yaw, origin=(.5, .5, .5))
            results['gt_bboxes_3d'] = type(boxes).cat([boxes, appended])
        return results

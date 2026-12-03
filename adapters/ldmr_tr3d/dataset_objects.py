"""Paste a sealed preceding-domain XYZRGB object crop into a legacy training sample."""
import numpy as np
from mmdet3d.datasets.builder import PIPELINES

from ldmr_unidet3d.dataset_objects import load_bank, place_objects


def attach_objects(pipeline, descriptor, stage, class_names, domain, protocol_id):
    """Keep crops in the same raw, aligned point frame as the carrier."""
    kinds = [item['type'] for item in pipeline]
    after = max(kinds.index('LoadAnnotations3D'),
                kinds.index('GlobalAlignment') if 'GlobalAlignment' in kinds else -1)
    pipeline.insert(after + 1, dict(type='TR3DDatasetObjectReplay',
        descriptor=descriptor, stage=stage, class_names=list(class_names),
        target_domain=domain, protocol_id=protocol_id))


@PIPELINES.register_module()
class TR3DDatasetObjectReplay:
    def __init__(self, descriptor, stage, class_names, target_domain, protocol_id):
        bank = load_bank(descriptor, stage - 1)
        if bank['protocol_id'] != protocol_id:
            raise ValueError('object bank belongs to a different dataset vocabulary')
        self.crops = bank['crops']
        self.classes = tuple(class_names)
        self.domain = target_domain

    def __call__(self, results):
        points = results['points']
        boxes = results['gt_bboxes_3d']
        gravity = boxes.tensor.numpy().copy()
        gravity[:, :3] = boxes.gravity_center.numpy()
        additions = place_objects(points.tensor.numpy(), gravity, self.crops, self.classes,
                                  target_domain=self.domain)
        if not additions:
            return results
        crops, placed, labels = zip(*additions)
        new_points = points.new_point(np.concatenate(crops))
        results['points'] = points.cat([points, new_points])
        gravity_boxes = np.stack(placed)
        # The legacy Depth boxes store bottom centers internally.
        gravity_boxes[:, 2] -= gravity_boxes[:, 5] * .5
        results['gt_bboxes_3d'] = boxes.cat([boxes, boxes.new_box(gravity_boxes)])
        results['gt_labels_3d'] = np.concatenate(
            [results['gt_labels_3d'], np.asarray(labels, dtype=np.int64)])
        return results

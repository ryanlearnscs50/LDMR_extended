"""Dataset-aware inputs to the original LDMR matcher, scorer and review sampler.

These helpers are not a training hook. A dataset LD collector and online
training integration must still supply sealed, real detector measurements.
"""
import json
import math

import numpy as np

from .learning_dynamics import reference_functions
from .reviewing import reference_reviewing
from .trajectories import validate_trajectory, score_design2
from .dataset_pseudo import prediction_arrays


class DatasetLDProtocol:
    """Adapt non-prefix global IDs to the existing exact-visibility validators.

    The validator calls seen_count to validate the stage. It validates labels
    against visible_classes explicitly, so IDs need not form a numeric prefix.
    """
    def __init__(self, protocol):
        self.native = protocol
        self.identity = protocol.identity

    def seen_count(self, stage):
        return len(self.native.seen_classes(stage))

    def visible_classes(self, stage, replay_from_stage=None):
        self.native.seen_datasets(stage)
        saved = stage if replay_from_stage is None else replay_from_stage
        if type(saved) is not int or not 1 <= saved <= stage:
            raise ValueError('invalid dataset LD saved stage')
        dataset = self.native.current_dataset(saved)
        return self.native.local_to_global[dataset]


def validate_dataset_trajectory(snapshots, protocol, expected_steps):
    metrics = validate_trajectory(snapshots, protocol=DatasetLDProtocol(protocol),
                                  expected_steps=expected_steps)
    for snapshot in snapshots:
        if snapshot['q_metric'] != 'f1' or snapshot['iou_thr'] != .25 or snapshot['eps'] != 1e-9:
            raise ValueError('dataset LDMR uses the original ScanNet F1/.25 policy')
        for seat in snapshot['seats']:
            try:
                key = json.loads(seat['scene_id'])
                if not isinstance(key, list) or len(key) != 2:
                    raise ValueError('expected a two-part qualified key')
                dataset, scene = key
            except (TypeError, ValueError):
                raise ValueError('LD scene must use a dataset-qualified scene key')
            if dataset != protocol.current_dataset(seat['save_stage']) or not isinstance(scene, str) or not scene:
                raise ValueError('LD scene domain differs from its saved dataset stage')
    return metrics


def score_dataset_design2(snapshots, protocol, expected_steps):
    validate_dataset_trajectory(snapshots, protocol, expected_steps)
    return score_design2(snapshots, protocol=DatasetLDProtocol(protocol), expected_steps=expected_steps)


def dataset_review_weights(snapshots, protocol, expected_steps):
    metrics = validate_dataset_trajectory(snapshots, protocol, expected_steps)
    stage = snapshots[-1]['stage']
    if stage < 2 or len(snapshots) < 2:
        raise ValueError('reviewing needs a later stage and two measurements')
    previous, current = [[seat for seat in rows if seat['save_stage'] < stage]
                         for rows in list(metrics.values())[-2:]]
    old = sorted({protocol.global_classes.index(name) for name in protocol.seen_classes(stage - 1)})
    policy = reference_reviewing()[2]['weight_policy']
    result = reference_functions()['scoring']['compute_reviewing_entry_weights_ld_drop'](
        previous, current, old_classes=old, iou_mode='0.25', q_metric='f1', eps=1e-9,
        **{key: value for key, value in policy.items() if key != 'type'})
    weights = {f"{s['scene_id']}_stage{s['save_stage']}": 1. for s in previous}
    weights.update(result['weights_by_uid'])
    result['weights_by_uid'] = weights
    return result


def dataset_review_indices(records, weights, *, seed, stage, review_k):
    candidates = []
    for row in records:
        candidate = {}
        if row.get('is_replay'):
            candidate.update(is_replay=True, replay_unique_id=
                f"{row['sample_idx']}_stage{row['replay_from_stage']}")
        candidates.append(candidate)
    expected = {c['replay_unique_id'] for c in candidates if c.get('is_replay')}
    if set(weights) != expected or any(not math.isfinite(w) or w < 1 for w in weights.values()):
        raise ValueError('review weights must cover exactly the saved dataset seats')
    return reference_reviewing()[1]['review_sample_indices'](candidates, dict(
        target_length=len(records), weights_by_replay_unique_id=weights,
        memory_share_max=.9, strict_memory_coverage=True,
        seed=seed + 9000 + 100 * stage + review_k + 1))


def measure_dataset_scene(prediction, gt_boxes, gt_labels, *, protocol, stage,
                          scene_id, save_stage, box_type_3d, box_mode_3d):
    visible = DatasetLDProtocol(protocol).visible_classes(stage, save_stage)
    seen = [protocol.global_classes.index(n) for n in protocol.seen_classes(stage)]
    boxes, labels, scores = prediction_arrays(prediction, seen)
    gt = np.asarray(gt_boxes, dtype=np.float32)
    target = np.asarray(gt_labels)
    if (gt.ndim != 2 or gt.shape[1] not in (6, 7) or target.shape != (len(gt),)
            or target.dtype.kind not in 'iu' or not np.isfinite(gt).all()
            or np.any(gt[:, 3:6] < 0) or not np.isin(target, visible).all()):
        raise ValueError('dataset LD GT must retain its saved native visibility')
    detections = box_type_3d(boxes, box_dim=boxes.shape[1], with_yaw=boxes.shape[1] == 7,
                             origin=(.5, .5, .5))
    return reference_functions()['match'](
        [dict(gt_num=len(gt), gt_boxes_upright_depth=gt, **{'class': target})],
        [dict(boxes_3d=detections, labels_3d=labels, scores_3d=scores)],
        seat_keys=[(scene_id, save_stage)], eval_class_indices=visible,
        iou_thr=.25, box_type_3d=box_type_3d, box_mode_3d=box_mode_3d,
        q_metric='f1', eps=1e-9)[0]

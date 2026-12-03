"""Dataset pseudo labels using LDMR's confidence, NMS and GT-conflict helpers.

Global labels use UniDet3D's exact-name union. Native gravity-centered box
geometry is retained, including ARKit yaw. Only the filtering envelopes are
axis-aligned, as in LDMR's canonical pseudo-label utilities.
"""
import hashlib
import json
from pathlib import Path
import runpy

import numpy as np

from .dataset_protocol import DatasetIncrementalProtocol
from .pseudo import _geometry, _unique_keys

POLICY_SOURCE = (Path(__file__).resolve().parents[2] /
    'configs/incremental/scannet/tr3d_dynamic_head_s5_pseudo_memory_ld_design2_reviewing.py')


def dataset_pseudo_policy(stage):
    if type(stage) is not int or not 2 <= stage <= 6:
        raise ValueError('dataset pseudo labels require stage 2 through 6')
    config = runpy.run_path(str(POLICY_SOURCE))['pseudo_label_config']
    return dict(confidence_threshold=config['stage_thresholds'].get(stage, config['confidence_threshold']),
                nms_threshold=config['nms_threshold'],
                max_pseudo_per_scene=config['max_pseudo_per_scene'],
                pseudo_vs_gt_iou_thr=config['pseudo_vs_gt_iou_thr'])


def prediction_arrays(record, eligible):
    if not isinstance(record, dict) or set(record) != {'boxes', 'labels', 'scores'}:
        raise ValueError('pseudo record requires boxes, labels and scores')
    boxes = np.asarray(record['boxes'], dtype=np.float32)
    labels = np.asarray(record['labels'])
    scores = np.asarray(record['scores'], dtype=np.float32)
    if boxes.shape == (0,):
        boxes = boxes.reshape(0, 6)
    if labels.shape == (0,):
        labels = labels.astype(np.int64)
    if (boxes.ndim != 2 or boxes.shape[1] not in (6, 7)
            or labels.shape != (len(boxes),) or labels.dtype.kind not in 'iu'
            or scores.shape != (len(boxes),) or not np.isfinite(boxes).all()
            or np.any(boxes[:, 3:6] <= 0) or not np.isfinite(scores).all()
            or np.any((scores < 0) | (scores > 1)) or not np.isin(labels, eligible).all()):
        raise ValueError('invalid geometry, scores or old-only labels in pseudo record')
    return boxes.copy(), labels.astype(np.int64, copy=True), scores.copy()


def aabb_envelopes(boxes):
    boxes = np.asarray(boxes, dtype=np.float32)
    if boxes.ndim != 2 or boxes.shape[1] not in (6, 7) or not np.isfinite(boxes).all():
        raise ValueError('expected finite native gravity boxes')
    result = boxes[:, :6].copy()
    if boxes.shape[1] == 7:
        c, s = np.abs(np.cos(boxes[:, 6])), np.abs(np.sin(boxes[:, 6]))
        result[:, 3] = c * boxes[:, 3] + s * boxes[:, 4]
        result[:, 4] = s * boxes[:, 3] + c * boxes[:, 4]
    return result


def select_dataset_pseudo(record, visible_gt, eligible, policy):
    """Original LDMR filter order; keep original oriented geometry by index."""
    boxes, labels, scores = prediction_arrays(record, eligible)
    ids = np.flatnonzero(scores >= policy['confidence_threshold'])
    envelopes = aabb_envelopes(boxes)
    kept = []
    for label in np.unique(labels[ids]):
        indices = ids[labels[ids] == label]
        local = _geometry()['nms_indices_iou'](
            envelopes[indices], scores[indices], policy['nms_threshold'])
        kept.extend(indices[local].tolist())
    ids = np.asarray(sorted(kept), dtype=np.int64)
    if len(ids) > policy['max_pseudo_per_scene']:
        ids = ids[np.argsort(scores[ids])[::-1][:policy['max_pseudo_per_scene']]]
    keep = _geometry()['filter_pseudo_by_iou_against_gt'](
        aabb_envelopes(visible_gt), envelopes[ids], policy['pseudo_vs_gt_iou_thr'])
    ids = ids[keep]
    return dict(boxes=boxes[ids], labels=labels[ids], scores=scores[ids])


def training_classes(protocol, stage, dataset):
    native = list(protocol.classes[dataset])
    if dataset == protocol.current_dataset(stage):
        native += [protocol.global_classes[i] for i in protocol.pseudo_classes(stage)]
    return native


def load_dataset_pseudo(path, protocol, stage, teacher_sha256, artifact_sha256=None,
                        verify_inputs=True, teacher_backbone='UniDet3D', teacher_method=None):
    raw = Path(path).read_bytes()
    if artifact_sha256 and hashlib.sha256(raw).hexdigest() != artifact_sha256:
        raise ValueError('pseudo artifact changed since configuration')
    payload = json.loads(raw, object_pairs_hook=_unique_keys)
    if (teacher_backbone not in ('UniDet3D', 'TR3D')
            or payload.get('teacher_backbone', 'UniDet3D') != teacher_backbone):
        raise ValueError('dataset pseudo teacher backbone mismatch')
    if teacher_method and payload.get('teacher_method') != teacher_method:
        raise ValueError('dataset pseudo teacher method mismatch')
    expected = dict(version=1, protocol_id=protocol.identity, stage=stage,
                    teacher_stage=stage - 1, teacher_sha256=teacher_sha256,
                    global_classes=list(protocol.global_classes),
                    eligible_global_ids=list(protocol.pseudo_classes(stage)),
                    coordinates='native_depth_gravity', policy=dataset_pseudo_policy(stage))
    if (not isinstance(payload, dict) or any(payload.get(k) != v for k, v in expected.items())
            or any(type(payload.get(k)) is not int for k in ('version', 'stage', 'teacher_stage'))):
        raise ValueError('dataset pseudo provenance or policy mismatch')
    for key in ('teacher_sha256', 'teacher_config_sha256'):
        value = payload.get(key)
        if not isinstance(value, str) or len(value) != 64 or any(c not in '0123456789abcdef' for c in value):
            raise ValueError('dataset pseudo requires checkpoint/config SHA256')
    from .sequence import verify_hashes
    for kind in ('annotations', 'geometry', 'sources'):
        hashes = payload.get(kind)
        if not isinstance(hashes, dict) or not hashes:
            raise ValueError(f'dataset pseudo requires hashed {kind}')
        if verify_inputs:
            verify_hashes(hashes, 'dataset pseudo ' + kind)
    records = payload.get('predictions')
    if not isinstance(records, dict) or not records:
        raise ValueError('dataset pseudo requires explicit scene coverage, including empty predictions')
    for key, record in records.items():
        if not isinstance(key, str) or not Path(key).is_absolute():
            raise ValueError('dataset pseudo scene key must be an absolute point path')
        prediction_arrays(record, protocol.pseudo_classes(stage))
    if set(records) != set(payload['geometry']):
        # Geometry hashes contain points only here; superpoints are bound by
        # the separate superpoints map to avoid ambiguous prediction coverage.
        raise ValueError('dataset pseudo prediction/point coverage mismatch')
    if teacher_backbone == 'TR3D':
        if payload.get('teacher_input_fields') != ['points'] or payload.get('superpoints') != {}:
            raise ValueError('TR3D pseudo teacher must use points only')
    else:
        if not isinstance(payload.get('superpoints'), dict) or not payload['superpoints']:
            raise ValueError('dataset pseudo requires hashed superpoints')
        if verify_inputs:
            verify_hashes(payload['superpoints'], 'dataset pseudo superpoints')
    return payload

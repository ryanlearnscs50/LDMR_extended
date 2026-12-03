"""Neutral prediction / ground-truth file format (numpy + pickle only).

This module imports nothing but the standard library and numpy, so a
detector in any framework (e.g. TR3D on mmdet3d 1.0) can write predictions
with it. Schema: protocol/FORMAT.md.
"""
import pickle

import numpy as np

FORMAT = 'cdcil-pred-v1'


def scene_key(lidar_path):
    """Scene id = point-cloud file name without its extension."""
    name = str(lidar_path).replace('\\', '/').rsplit('/', 1)[-1]
    return name.rsplit('.', 1)[0]


def make_record(dataset, scene, boxes, scores, labels, with_yaw):
    """One scene's predictions.

    boxes: (N, 7) float, [x, y, z_bottom, dx, dy, dz, yaw] — the `.tensor` of
        an mmdet3d DepthInstance3DBoxes (bottom-centre origin). (N, 6) is
        accepted and padded with yaw = 0.
    scores: (N,) float. labels: (N,) int, indices into the header's classes.
    with_yaw: True only for ARKitScenes (rotated boxes).
    """
    boxes = np.asarray(boxes, dtype=np.float32)
    if boxes.size == 0:
        boxes = boxes.reshape(0, 7)
    if boxes.shape[1] == 6:
        boxes = np.concatenate([boxes, np.zeros((len(boxes), 1), np.float32)], 1)
    assert boxes.shape[1] == 7, boxes.shape
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    labels = np.asarray(labels, dtype=np.int64).reshape(-1)
    assert len(boxes) == len(scores) == len(labels)
    return dict(dataset=str(dataset), scene=str(scene), boxes=boxes,
                scores=scores, labels=labels, with_yaw=bool(with_yaw))


def write(path, records, classes, kind='pred', **meta):
    """kind='pred' or 'gt'. `classes` is the label vocabulary of `labels`
    (for predictions: the stage's unified class list; for GT the canonical
    labels are per dataset, see export_predictions)."""
    header = dict(format=FORMAT, kind=kind, classes=list(classes), **meta)
    with open(path, 'wb') as f:
        pickle.dump(dict(header=header, records=list(records)), f,
                    protocol=4)


def read(path):
    with open(path, 'rb') as f:
        obj = pickle.load(f)
    assert obj['header']['format'] == FORMAT, obj['header']
    return obj['header'], obj['records']


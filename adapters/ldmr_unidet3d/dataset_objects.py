"""Self-contained object memory for the six-domain native export format."""
from collections import defaultdict
from functools import lru_cache
import json
import os
from pathlib import Path
import pickle
import runpy
import tempfile

import numpy as np

from .dataset_protocol import DATASET_ORDER, DatasetIncrementalProtocol
from .dataset_pseudo import aabb_envelopes
from .pseudo import ROOT, _geometry
from .sequence import sha256, verify_hashes


@lru_cache(maxsize=1)
def _extractor():
    # The same NumPy crop used by ObjectMemoryBank, without importing either host.
    return runpy.run_path(str(ROOT / 'mmdet3d/datasets/object_crop.py'))['extract_object_points']


def load_bank(descriptor, expected_stage):
    if descriptor['stage'] != expected_stage:
        raise ValueError('object bank descriptor belongs to another stage')
    verify_hashes({descriptor['path']: descriptor['sha256']}, 'dataset object bank')
    with open(descriptor['path'], 'rb') as stream:
        bank = pickle.load(stream)
    if (bank['version'] != 1 or bank['stage'] != expected_stage or not bank['crops']
            or any(not 1 <= c['stage'] <= expected_stage for c in bank['crops'])):
        raise ValueError('invalid object bank format or population stages')
    for crop in bank['crops']:
        if not np.isfinite(crop['points']).all():
            raise ValueError('nonfinite XYZRGB in stored object crop')
    return bank


def publish_bank(exports_path, stage, output, *, previous=None, seed=0):
    """Read the current training export once. Older crops come from the pinned bank."""
    if type(stage) is not int or not 1 <= stage <= len(DATASET_ORDER) or (stage > 1) != bool(previous):
        raise ValueError('each later stage needs its preceding object bank')
    domain = DATASET_ORDER[stage - 1]
    manifest_hash = sha256(exports_path)
    entry = json.loads(Path(exports_path).read_text())[domain]
    with open(entry['train'], 'rb') as stream:
        export = pickle.load(stream)
    protocol = DatasetIncrementalProtocol(export['dataset_classes'])
    if (export['format_version'] != 1 or export['split'] != 'train' or export['dataset'] != domain
            or export['protocol_id'] != protocol.identity
            or tuple(export['global_classes']) != protocol.global_classes):
        raise ValueError('object population requires the matching native training export')
    verify_hashes(export['annotations_sha256'], 'object candidate annotations')
    buckets = defaultdict(list)
    if previous:
        prior = load_bank(previous, stage - 1)
        if (prior['protocol_id'], prior['manifest_sha256'], prior['seed']) != (
                protocol.identity, manifest_hash, seed):
            raise ValueError('object bank belongs to another dataset sequence')
        for crop in prior['crops']:
            buckets[crop['class_name']].append(crop)
    rng = np.random.default_rng(np.random.SeedSequence([seed, stage]))
    seen = set()
    for record in export['records']:
        sid = record['sample_idx']
        if record['dataset'] != domain or sid in seen:
            raise ValueError('object candidates need distinct current-domain scenes')
        seen.add(sid)
        ann = record['annos']
        boxes = np.asarray(ann['gt_boxes_upright_depth'], dtype=np.float32)
        labels = np.asarray(ann['class'])
        if (boxes.ndim != 2 or boxes.shape[1] not in (6, 7) or len(boxes) != len(labels)
                or not np.isfinite(boxes).all() or labels.dtype.kind not in 'iu'
                or not set(labels.tolist()).issubset(protocol.local_to_global[domain])):
            raise ValueError('invalid native object targets')
        points = np.fromfile(record['lidar_points']['lidar_path'], np.float32).reshape(-1, 6)
        matrix = np.asarray(ann['axis_align_matrix'])
        points[:, :3] = points[:, :3] @ matrix[:3, :3].T + matrix[:3, 3]
        if domain == 'arkitscenes':
            points[:, 3:6] *= 255
        for idx, (box, label) in enumerate(zip(boxes, labels)):
            crop = _extractor()(points, box, crop_tolerance=.01)
            if len(crop) < 20:
                continue
            if not np.isfinite(crop).all():
                raise ValueError(f'nonfinite XYZRGB in object {idx} of scene {sid}')
            name = protocol.global_classes[label]
            box7 = np.zeros(7, np.float32)
            box7[:len(box)] = box
            item = dict(class_name=name, bbox=box7, points=crop, scene_id=sid,
                        object_idx=idx, stage=stage)
            bucket = buckets[name]
            if len(bucket) < 100:
                bucket.append(item)
            else:
                bucket[rng.integers(len(bucket))] = item
    crops = [c for bucket in buckets.values() for c in bucket]
    if not crops:
        raise ValueError('no native objects meet the 20-point minimum')
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(version=1, stage=stage, manifest_sha256=manifest_hash, seed=seed,
                   protocol_id=protocol.identity, classes=protocol.global_classes, crops=crops,
                   previous_sha256=previous['sha256'] if previous else None)
    with tempfile.NamedTemporaryFile(dir=output.parent) as stream:
        pickle.dump(payload, stream, protocol=4)  # Compatible with the legacy interpreter.
        stream.flush()
        os.link(stream.name, output)
    return dict(path=str(output), stage=stage, sha256=sha256(output))


def place_objects(points, occupied_boxes, crops, class_names, *, rng=None, probability=.7,
                  max_objects=3, target_domain=None):
    """Sample classes uniformly and place old GT into native destination coordinates."""
    rng = np.random if rng is None else rng
    if not len(points) or rng.random() >= probability:
        return []
    labels = {name: i for i, name in enumerate(class_names)}
    buckets = defaultdict(list)
    for crop in crops:
        if crop['class_name'] not in labels:
            raise ValueError('stored class absent from destination vocabulary')
        buckets[crop['class_name']].append(crop)
    names = list(buckets)
    if not names:
        return []
    occupied = aabb_envelopes(occupied_boxes)
    lower, upper = points[:, :3].min(axis=0), points[:, :3].max(axis=0)
    placed = []
    for _ in range(max_objects):
        name = names[rng.choice(len(names))]
        bucket = buckets[name]
        crop = bucket[rng.choice(len(bucket))]
        box = crop['bbox'].copy()
        # Preserve the stored orientation. Axis-aligned heads use the envelope.
        half_extent = aabb_envelopes(box[None])[0, 3:5] / 2
        low, high = lower[:2] + half_extent, upper[:2] - half_extent
        if np.any(low > high):
            continue
        for _ in range(10):
            xy = rng.uniform(low, high) + rng.uniform(-1, 1, 2)
            box[:2] = np.clip(xy, low, high)
            box[2] = lower[2] + box[5] / 2
            envelope = aabb_envelopes(box[None])
            if np.any(_geometry()['pairwise_aligned_iou'](envelope, occupied) > .3):
                continue
            obj = crop['points'].copy()
            c, s = np.cos(box[6]), np.sin(box[6])
            obj[:, :2] = obj[:, :2] @ np.array([[c, s], [-s, c]])
            obj[:, :3] += box[:3]
            if target_domain == 'arkitscenes':
                obj[:, 3:6] /= 255
            placed.append((obj, box, labels[name]))
            occupied = np.concatenate((occupied, envelope))
            break
    return placed

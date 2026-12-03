"""Fixed native training seats for dataset LDMR detector measurements."""
from copy import deepcopy
from pathlib import Path

import numpy as np


def persisted_measurement_context(context):
    """Hash the same JSON representation that audit consumers will reload.

    Native configs can contain integer label-map keys. Sorting those keys before
    serialization differs from sorting their persisted string equivalents.
    """
    import json
    return json.loads(json.dumps(context, allow_nan=False))


def load_dataset_collection(directory, protocol, stage, *, expected_steps,
                            expected_complete_sha256, allow_diagnostic=False,
                            context_recovery=None, context_recovery_sha256=None):
    """Load a completed detector collection bound to an external receipt.

    A preflight or partial collection is never a trajectory. Consumers supply
    their planned boundaries and completion digest; an internally consistent
    short run cannot silently replace the requested full measurement schedule.
    """
    import json
    from .collection import context_digest
    from .sequence import sha256, verify_hashes
    from .trajectories import load_snapshot
    from .dataset_learning_dynamics import (
        DatasetLDProtocol, validate_dataset_trajectory, score_dataset_design2)
    directory = Path(directory).resolve()
    complete_path = directory/'complete.json'
    verify_hashes({str(complete_path): expected_complete_sha256}, 'dataset collection receipt')
    complete = json.loads(complete_path.read_text())
    steps = list(expected_steps)
    names = {'context.json', 'scores.json'} | {f'snapshot_{s}.json' for s in steps}
    if (complete.get('status') != 'complete' or complete.get('steps') != steps
            or set(complete.get('artifacts', {})) != names):
        raise ValueError('dataset collection is incomplete or differs from planned boundaries')
    artifacts = {str(directory/name): digest for name,digest in complete['artifacts'].items()}
    verify_hashes(artifacts, 'dataset collection artifacts')
    context = json.loads((directory/'context.json').read_text())
    measurement_digest = context_digest(context)
    recovery = None
    if context_recovery is not None or context_recovery_sha256 is not None:
        from .dataset_context_recovery import verify_recovery
        recovery = verify_recovery(directory, expected_complete_sha256,
                                   context_recovery, context_recovery_sha256)
        measurement_digest = recovery['original_measurement_sha256']
    if (context.get('protocol_id') != protocol.identity or context.get('stage') != stage
            or context.get('expected_steps') != steps
            or measurement_digest != complete.get('measurement_sha256')):
        raise ValueError('dataset collection measurement context differs')
    if (context.get('diagnostic_scene_limit') != complete.get('diagnostic_scene_limit')
            or (context.get('diagnostic_scene_limit') is not None and not allow_diagnostic)):
        raise ValueError('diagnostic dataset collection cannot update a full bank')
    for name in ('inputs', 'sources'):
        verify_hashes(context[name], 'dataset collection ' + name)
    verify_hashes(complete['checkpoints'], 'dataset collection checkpoints')
    if len(complete['checkpoints']) != len(steps):
        raise ValueError('dataset collection requires one checkpoint per boundary')
    snapshots = [load_snapshot(directory/f'snapshot_{s}.json', DatasetLDProtocol(protocol),
        expected_sha256=complete['artifacts'][f'snapshot_{s}.json']) for s in steps]
    validate_dataset_trajectory(snapshots, protocol, steps)
    checkpoint_hashes = list(complete['checkpoints'].values())
    seats = context['seats']
    expected_seats = {(s['scene_id'], s['save_stage']) for s in seats}
    if len(expected_seats) != len(seats) or complete['seats'] != len(seats):
        raise ValueError('dataset collection seat receipt differs from native pool')
    for snapshot,digest in zip(snapshots,checkpoint_hashes):
        if (snapshot['stage'] != stage or snapshot['measurement_sha256'] != complete['measurement_sha256']
                or snapshot['checkpoint_sha256'] != digest
                or {(s['scene_id'], s['save_stage']) for s in snapshot['seats']} != expected_seats):
            raise ValueError('dataset snapshot differs from its checkpoint or native seat receipt')
    scores = score_dataset_design2(snapshots, protocol, steps)
    if json.loads((directory/'scores.json').read_text()) != json.loads(json.dumps(scores)):
        raise ValueError('dataset collection scores differ from original LDMR scoring')
    if 'online_reviews' in complete:
        from .dataset_learning_dynamics import dataset_review_weights, dataset_review_indices
        reviews = complete['online_reviews']
        review_steps = steps[1:-1] if stage > 1 else []
        if set(reviews) != {f'review_{s}.json' for s in review_steps}:
            raise ValueError('online collection lacks planned reviewing receipts')
        pool = context.get('review_pool', [])
        pool_seats = {(r['sample_idx'], r['replay_from_stage']) for r in pool}
        if (len(pool_seats) != len(pool) or pool_seats != expected_seats
                or any(r['is_replay'] != (r['replay_from_stage'] < stage) for r in pool)):
            raise ValueError('online reviewing pool differs from native measurement seats')
        if reviews:
            verify_hashes({str(directory/n): h for n,h in reviews.items()}, 'online reviewing receipts')
        for review_k,step in enumerate(review_steps):
            prefix = steps[:steps.index(step)+1]
            weights = dataset_review_weights(snapshots[:len(prefix)], protocol, prefix)['weights_by_uid']
            indices, debug = dataset_review_indices(pool, weights, seed=context['review_seed'],
                stage=stage, review_k=review_k)
            expected = dict(review_k=review_k, steps=prefix, weights_by_uid=weights,
                            indices=list(indices), debug=debug)
            actual = json.loads((directory/f'review_{step}.json').read_text())
            if actual != json.loads(json.dumps(expected)):
                raise ValueError('online reviewing differs from original LD-drop sampler')
    verify_hashes(artifacts, 'dataset collection artifacts')
    verify_hashes({str(complete_path): expected_complete_sha256}, 'dataset collection receipt')
    if recovery is not None:
        verify_recovery(directory, expected_complete_sha256, context_recovery, context_recovery_sha256)
    return dict(context=context, snapshots=snapshots, scores=scores,
        complete_sha256=sha256(complete_path), context_recovery=recovery)


def dataset_seat_pool(records, protocol, stage, replay_seats, scene_limit=None):
    """Current-domain training scenes plus explicitly selected old bank seats.

    Records are native training exports, never validation examples. Only the
    current domain can be limited for diagnostics; every requested replay seat
    remains present. Saved visibility comes from its domain, including shared
    names whose global classifier rows are not a numeric prefix.
    """
    current = protocol.current_dataset(stage)
    if scene_limit is not None and (type(scene_limit) is not int or scene_limit < 1):
        raise ValueError('positive diagnostic scene limit required')
    if not isinstance(replay_seats, list):
        raise ValueError('explicit replay seat list required')
    requested = {}
    for seat in replay_seats:
        if (set(seat) != {'scene_id', 'save_stage'}
                or type(seat['save_stage']) is not int
                or not 1 <= seat['save_stage'] < stage
                or not isinstance(seat['scene_id'], str)):
            raise ValueError('invalid previous-domain replay seat')
        sid = seat['scene_id']
        if sid in requested:
            raise ValueError('duplicate dataset replay seat')
        requested[sid] = seat['save_stage']
    if (stage == 1 and requested) or (stage > 1 and not requested):
        raise ValueError('later LDMR stages require saved replay seats')
    result, found, ids = [], set(), set()
    natural = 0
    for record in records:
        sid, domain = record['sample_idx'], record['dataset']
        if sid in ids:
            raise ValueError('duplicate native training scene')
        ids.add(sid)
        path = record['lidar_points']['lidar_path']
        if sid != protocol.scene_key(domain, Path(path).name):
            raise ValueError('qualified scene ID differs from native point path')
        if domain == current:
            if scene_limit is not None and natural >= scene_limit:
                continue
            natural += 1
            saved = stage
        elif sid in requested:
            saved = requested[sid]
            if domain != protocol.current_dataset(saved):
                raise ValueError('replay seat domain differs from saved stage')
            found.add(sid)
        else:
            continue
        ann = record['annos']
        boxes = np.asarray(ann['gt_boxes_upright_depth'], dtype=np.float32)
        labels = np.asarray(ann['class'])
        if (boxes.ndim != 2 or boxes.shape[1] not in (6, 7)
                or labels.shape != (len(boxes),) or labels.dtype.kind not in 'iu'
                or not np.isfinite(boxes).all() or np.any(boxes[:, 3:6] < 0)
                or not np.isin(labels, protocol.local_to_global[domain]).all()
                or ann['gt_num'] != len(boxes)):
            raise ValueError('dataset LD targets differ from native visibility')
        result.append(dict(scene_id=sid, save_stage=saved, dataset=domain,
            lidar_path=path, boxes=boxes.tolist(), labels=labels.tolist()))
    if found != set(requested) or not natural:
        raise ValueError('missing current or replay training scenes')
    return sorted(result, key=lambda r: (r['save_stage'], r['scene_id']))


def bind_dataset_geometry(seats, native_geometry):
    """Attach only inference geometry; GT stays outside the model input."""
    geometry = []
    for seat in seats:
        row = deepcopy(native_geometry[seat['scene_id']])
        if (set(row) - {'lidar_points', 'lidar_path', 'super_pts_path', 'axis_align_matrix'}
                or row.get('lidar_path') != seat['lidar_path']
                or row.get('lidar_points', {}).get('lidar_path') != seat['lidar_path']
                or not row.get('super_pts_path')):
            raise ValueError('dataset LD geometry must match its annotation-free native scene')
        geometry.append(row)
    return geometry

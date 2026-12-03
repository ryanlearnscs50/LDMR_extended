"""Feed dataset-qualified native scenes to the original LDMR scene bank.

Use in the legacy environment. This is a scorer/bank bridge, not an enabled
dataset training method; sealed real LD collection and online hooks remain open.
"""
from collections import Counter
import numpy as np

from mmdet3d.datasets.scene_memory_bank import SceneMemoryBank
from ldmr_unidet3d.dataset_learning_dynamics import (
    score_dataset_design2, validate_dataset_trajectory)
from ldmr_unidet3d.selection import reference_scene_policy


def update_dataset_bank_from_collection(bank, records, protocol, stage, directory,
                                        *, expected_steps, expected_complete_sha256,
                                        allow_diagnostic=False, context_recovery=None, context_recovery_sha256=None):
    """Require completed measurements and exact native GT before bank mutation."""
    from ldmr_unidet3d.dataset_collection import load_dataset_collection
    collection = load_dataset_collection(directory, protocol, stage,
        expected_steps=expected_steps, expected_complete_sha256=expected_complete_sha256,
        allow_diagnostic=allow_diagnostic, context_recovery=context_recovery,
        context_recovery_sha256=context_recovery_sha256)
    pool = {(r['sample_idx'], stage): r for r in records}
    if len(pool) != len(records):
        raise ValueError('duplicate current dataset bank candidates')
    pool.update({(e['scene_id'], e['save_stage']): e['snapshot']['data_info']
                 for e in bank.list_memory_entries()})
    measured = collection['context']['seats']
    if {(s['scene_id'], s['save_stage']) for s in measured} != set(pool):
        raise ValueError('sealed collection does not cover the actual bank candidates')
    for seat in measured:
        row = pool[seat['scene_id'], seat['save_stage']]
        ann = row['annos']
        boxes = np.asarray(ann['gt_boxes_upright_depth'], dtype=np.float32)
        targets = np.asarray(seat['boxes'], dtype=np.float32).reshape(boxes.shape)
        if (row['dataset'] != seat['dataset']
                or row['lidar_points']['lidar_path'] != seat['lidar_path']
                or not np.array_equal(boxes, targets)
                or not np.array_equal(ann['class'], seat['labels'])):
            raise ValueError('bank native geometry or labels differ from sealed LD targets')
    return update_dataset_bank(bank, records, protocol, stage,
        collection['snapshots'], expected_steps)


def make_dataset_bank(protocol, scene_counts, *, budget=120, seed=200):
    if set(scene_counts) != set(range(1, 7)) or any(type(v) is not int or v < 1 for v in scene_counts.values()):
        raise ValueError('dataset bank needs six positive native training scene counts')
    return SceneMemoryBank(**dict(reference_scene_policy(), max_memory_scenes=budget,
        total_training_scenes=sum(scene_counts.values()), stage_scene_counts=scene_counts,
        random_seed=seed, debug_mode=False))


def update_dataset_bank(bank, records, protocol, stage, snapshots, expected_steps):
    metrics = validate_dataset_trajectory(snapshots, protocol, expected_steps)
    dataset = protocol.current_dataset(stage)
    if not records or any(r['dataset'] != dataset for r in records):
        raise ValueError('bank candidates must belong to the current dataset only')
    pool = {(r['sample_idx'], stage): r for r in records}
    if len(pool) != len(records):
        raise ValueError('duplicate qualified current-domain scenes')
    entries = bank.list_memory_entries()
    if any(e['save_stage'] >= stage for e in entries):
        raise ValueError('dataset bank contains a current/future stage already')
    pool.update({(e['scene_id'], e['save_stage']): e['snapshot']['data_info'] for e in entries})
    for seats in metrics.values():
        if {(s['scene_id'], s['save_stage']) for s in seats} != set(pool):
            raise ValueError('dataset LD measurements do not cover the exact current/replay pool')
        for seat in seats:
            record = pool[seat['scene_id'], seat['save_stage']]
            counts = Counter(map(int, record['annos']['class']))
            if any(stat['gt_count'] != counts.get(int(cid), 0) for cid, stat in seat['classes'].items()):
                raise ValueError('dataset LD GT counts differ from native saved annotations')
    payload = score_dataset_design2(snapshots, protocol, expected_steps)
    payload['stage_id'] = stage
    mappings = dict(model_idx_to_name=dict(enumerate(protocol.global_classes)))
    bank.add_stage_scenes(stage_id=stage, scene_infos=records,
        seen_classes=list(protocol.local_to_global[dataset]), mappings=mappings,
        learning_dynamics_design2_payload=payload)
    return payload

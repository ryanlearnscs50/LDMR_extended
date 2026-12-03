"""Explicit LDMR extension identity and additional replay exposure.

The reference current-domain recipe remains the base. The replay allocation is our
method addition: retain every saved seat, plus one weighted draw per saved seat,
then pad memory alone to full two-rank batches. This is not reference FT exposure.
"""
import hashlib
import json
import math
from .contract import PROTOCOL_ID,stage_spec

BANK_BUDGET=120


def contract():
    from .methods import method_contract
    from ldmr_unidet3d.selection import reference_scene_policy
    from ldmr_unidet3d.reviewing import reference_reviewing
    return dict(method='ldmr',base_protocol_id=PROTOCOL_ID,
        pseudo=method_contract('pseudo'),extra_memory='native_saved_scene_replay_separate_batches',
        bank_budget=BANK_BUDGET,bank_policy=reference_scene_policy(),
        observation='uniform_revealed_student_native_gt_original_f1_iou25',
        reviewing=reference_reviewing()[2],current_sampling='unchanged_reference_partition_and_padding',
        replay_allocation='one_coverage_plus_one_weighted_draw_per_seat_then_pad8',
        replay_membership='fixed_between_review_boundaries_shuffled_each_epoch',
        optimizer='fresh_per_stage',epochs='reference_epochs',
        replay_labels='saved_revealed_to_current_by_exact_name')


def identity():
    return hashlib.sha256(json.dumps(contract(),sort_keys=True).encode()).hexdigest()


def exposure(stage,seats):
    spec=stage_spec(stage)
    if type(seats) is not int or not 0<=seats<=BANK_BUDGET or (stage==1)!=(seats==0):
        raise ValueError('LDMR requires no memory at stage1 and a bounded nonempty bank thereafter')
    draws=math.ceil(2*seats/8)*8
    steps=spec['steps_per_epoch']+draws//8
    return dict(replay_seats=seats,replay_requested_draws=2*seats,replay_padded_draws=draws,
                current_steps_per_epoch=spec['steps_per_epoch'],steps_per_epoch=steps,
                optimizer_steps=spec['epochs']*steps)


def validate_completed(meta,stage):
    spec=stage_spec(stage)
    expected=exposure(stage,meta.get('cdcil_replay_seats'))
    if (meta.get('analysis_only') or meta.get('cdcil_protocol_id')!=PROTOCOL_ID
            or meta.get('cdcil_stage')!=stage or meta.get('cdcil_method')!='ldmr'
            or meta.get('cdcil_method_id')!=identity() or meta.get('epoch')!=spec['epochs']
            or meta.get('iter')!=expected['optimizer_steps'] or meta.get('cdcil_exposure')!=expected):
        raise ValueError('checkpoint is not a completed aligned LDMR stage with explicit replay exposure')
    return expected

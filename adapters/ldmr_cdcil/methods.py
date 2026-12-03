"""Method identity layered on the shared reference training/evaluation protocol."""
import hashlib
import json
from .contract import PROTOCOL_ID, validate_checkpoint_metadata


def method_contract(method):
    if method == 'ldmr':
        from .ldmr_method import contract
        return contract()
    if method == 'tr3d_obj':
        return dict(method=method, base_protocol_id=PROTOCOL_ID,
                    pseudo=method_contract('pseudo'), extra_memory='prior_native_object_crops',
                    budget_per_class=100, min_points=20, crop_tolerance=.01,
                    selection='random_replacement', sampling='class_uniform',
                    probability=.7, max_objects=3, collision_iou=.3)
    if method == 'fine_tuning':
        return dict(method=method, base_protocol_id=PROTOCOL_ID, extra_memory='none')
    if method != 'pseudo':
        raise ValueError('unsupported six-domain method')
    from ldmr_unidet3d.dataset_pseudo import dataset_pseudo_policy
    return dict(method='pseudo', base_protocol_id=PROTOCOL_ID, extra_memory='none',
                teacher='previous_completed_stage_single_model',
                targets='old_names_absent_from_current_annotations',
                current_gt='unchanged_native_supervision',
                inference='revealed_vocabulary_uniform_geometry',
                policies={str(s):dataset_pseudo_policy(s) for s in range(2,7)})


def method_id(method):
    contract = method_contract(method)
    if method == 'fine_tuning':
        return PROTOCOL_ID
    return hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()


def validate_completed(meta, stage, method='fine_tuning'):
    if method == 'ldmr':
        from .ldmr_method import validate_completed as validate_ldmr
        return validate_ldmr(meta, stage)
    expected = method_id(method)
    if meta.get('analysis_only') or meta.get('cdcil_method') != method:
        raise ValueError('checkpoint is not a completed stage of the requested method')
    if method != 'fine_tuning' and meta.get('cdcil_method_id') != expected:
        raise ValueError('checkpoint method contract differs')
    # The exposure, base protocol and stage invariants are identical to FT.
    validate_checkpoint_metadata(dict(meta, cdcil_method='fine_tuning'), stage)

"""Stage-aware inputs to the unchanged LDMR scene matcher and scorer.

Model heads grow/reorder; measurement storage uses stable exact-name union IDs.
This conversion is for LD bookkeeping only, never detector training labels.
The caller owns annotation-free inference and checkpoint/context provenance.
"""
import numpy as np
from .contract import ORDER, manifest, stage_spec
from .contexts import validate_prediction_context, replay_context
from .labels import remap


def scoring_protocol():
    from ldmr_unidet3d.dataset_protocol import DatasetIncrementalProtocol
    return DatasetIncrementalProtocol(manifest()['datasets_classes'])


def measurement_inputs(prediction, prediction_context, target_boxes, target_labels,
                       target_context, stage):
    """Validate explicit emitting/saved spaces and convert both to stable IDs.

    Targets keep their native saved-domain visibility even when stored in a
    revealed vocabulary. No target rows are removed or reassigned by geometry.
    """
    from ldmr_unidet3d.dataset_pseudo import prediction_arrays
    spec = stage_spec(stage)
    validate_prediction_context(prediction_context)
    if prediction_context['source_stage'] != stage:
        raise ValueError('LD predictions must come from the measured student stage')
    domain, saved = target_context['dataset'], target_context['saved_stage']
    expected = replay_context(domain, saved, target_context['label_space'])
    if target_context != expected or saved > stage or domain != ORDER[saved - 1]:
        raise ValueError('LD target context must identify its native arrival stage')
    if domain not in prediction_context['datasets']:
        raise ValueError('LD inference context does not route the measured domain')
    protocol = scoring_protocol()
    boxes, labels, scores = prediction_arrays(prediction, np.arange(len(spec['classes'])))
    stable_predictions = remap(labels, prediction_context['source_classes'], protocol.global_classes)
    stable_targets = remap(target_labels, target_context['source_classes'], protocol.global_classes)
    gt = np.asarray(target_boxes, dtype=np.float32)
    if (gt.ndim != 2 or gt.shape[1] not in (6, 7) or len(gt) != len(stable_targets)
            or not np.isfinite(gt).all() or np.any(gt[:, 3:6] < 0)
            or not np.isin(stable_targets, protocol.local_to_global[domain]).all()):
        raise ValueError('LD targets must retain finite native boxes and saved visibility')
    return dict(boxes=boxes, labels=stable_predictions, scores=scores), gt.copy(), stable_targets


def measure_scene(prediction, prediction_context, target_boxes, target_labels,
                  target_context, *, stage, scene_id, box_type_3d, box_mode_3d):
    from ldmr_unidet3d.dataset_learning_dynamics import measure_dataset_scene
    protocol = scoring_protocol()
    import json
    try:
        domain, name = json.loads(scene_id)
    except (ValueError, TypeError):
        raise ValueError('LD requires a dataset-qualified scene identity')
    if (domain != target_context['dataset'] or not isinstance(name, str) or not name
            or scene_id != protocol.scene_key(domain, name)):
        raise ValueError('LD scene identity differs from saved target domain')
    pred, boxes, labels = measurement_inputs(prediction, prediction_context,
        target_boxes, target_labels, target_context, stage)
    return measure_dataset_scene(pred, boxes, labels, protocol=protocol, stage=stage,
        scene_id=scene_id, save_stage=target_context['saved_stage'],
        box_type_3d=box_type_3d, box_mode_3d=box_mode_3d)

def review_weights_for_paths(snapshots, context, steps):
    """Translate original scorer UIDs to exact replay sampler paths, no defaults."""
    from ldmr_unidet3d.dataset_learning_dynamics import dataset_review_weights
    weights = dataset_review_weights(snapshots, scoring_protocol(), steps)['weights_by_uid']
    seats = [s for s in context['seats'] if s['save_stage'] < context['stage']]
    expected = {f"{s['scene_id']}_stage{s['save_stage']}" for s in seats}
    if set(weights) != expected:
        raise ValueError('LD weights differ from exact saved replay seats')
    return {s['lidar_path']:weights[f"{s['scene_id']}_stage{s['save_stage']}"] for s in seats}

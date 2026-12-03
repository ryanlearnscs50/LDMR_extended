"""Single-network prediction config for pseudo teachers and LD probes.

Unlike monitoring configs, every requested domain (including the next unseen
one) emits the full *source* stage vocabulary. Native angle heads are retained;
NMS/trimming use the reference uniform readout. No GT or teacher is added to the
network. A caller must verify the checkpoint identity before inference.
"""
from copy import deepcopy
from .contexts import prediction_context
from .contract import ORDER, stage_spec


def model_config(source_stage, datasets):
    from incremental.config_builders import load_joint_cfg, dataset_registry, build_model_cfg
    context = prediction_context(source_stage, datasets)
    base = load_joint_cfg()
    registry = dataset_registry(base)
    overrides = dict(use_superpoints=False, fast_nms=True, iou_thr=0.5)
    entries = [(name, context['source_classes'], overrides) for name in context['datasets']]
    model = build_model_cfg(base.model, registry, entries, model_type='UniDet3DIncremental')
    return model, context


def teacher_model_config(student_stage):
    stage_spec(student_stage)
    if student_stage == 1:
        raise ValueError('stage1 has no previous teacher')
    return model_config(student_stage - 1, [ORDER[student_stage - 1]])


def select_pseudo(record, gt_gravity_boxes, context, student_stage):
    """Reuse our method's filtering while correcting its positional label space.

    Old names already annotated in the current domain are excluded. All current
    GT boxes participate in conflict removal; their labels are never filtered.
    This is a method addition, not a pseudo algorithm supplied by the reference.
    """
    import numpy as np
    from .contract import manifest
    from .contexts import validate_prediction_context, prediction_to_stage
    from ldmr_unidet3d.dataset_pseudo import (prediction_arrays,
        select_dataset_pseudo, dataset_pseudo_policy)
    validate_prediction_context(context)
    spec = stage_spec(student_stage)
    if student_stage == 1 or context['source_stage'] != student_stage - 1:
        raise ValueError('pseudo teacher must be the immediately preceding stage')
    boxes, labels, scores = prediction_arrays(record, np.arange(len(context['source_classes'])))
    mapped = prediction_to_stage(labels, context, spec['dataset'], student_stage)
    annotated = set(manifest()['datasets_classes'][spec['dataset']])
    eligible = [i for i, name in enumerate(spec['classes'])
                if name in context['source_classes'] and name not in annotated]
    keep = np.isin(mapped, eligible)
    return select_dataset_pseudo(dict(boxes=boxes[keep], labels=mapped[keep], scores=scores[keep]),
                                gt_gravity_boxes, eligible, dataset_pseudo_policy(student_stage))


def strip_teacher(checkpoint, prefix='teacher.'):
    """Copy then delete teacher weights in place, preserving spconv metadata."""
    if prefix != 'teacher.':
        raise ValueError('only the explicit teacher namespace may be stripped')
    result = deepcopy(checkpoint)
    state = result['state_dict']
    for key in list(state):
        if key.startswith(prefix):
            del state[key]
    if hasattr(state, '_metadata'):
        for key in list(state._metadata):
            if key == 'teacher' or key.startswith(prefix):
                del state._metadata[key]
    return result

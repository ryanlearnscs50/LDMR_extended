"""Explicit label-space receipts for method inference and saved replay.

These contexts identify the reference protocol and emitting vocabulary. They
are not proof of a completed checkpoint; launchers must validate that separately.
"""
from .contract import PROTOCOL_ID, ORDER, manifest, stage_spec
from .labels import remap


def prediction_context(stage, datasets):
    spec = stage_spec(stage)
    datasets = list(datasets)
    if not datasets or len(set(datasets)) != len(datasets) or any(d not in ORDER for d in datasets):
        raise ValueError('prediction context needs unique known domains')
    return dict(version=1, protocol_id=PROTOCOL_ID, source_stage=stage,
                source_classes=list(spec['classes']), datasets=datasets,
                label_space='revealed', geometry='uniform')


def validate_prediction_context(context):
    expected = prediction_context(context['source_stage'], context['datasets'])
    if context != expected:
        raise ValueError('prediction context differs from emitting stage vocabulary/protocol')
    return context


def prediction_to_stage(labels, context, dataset, target_stage):
    validate_prediction_context(context)
    if dataset not in context['datasets']:
        raise ValueError('prediction domain absent from context')
    target = stage_spec(target_stage)
    if target_stage < context['source_stage']:
        raise ValueError('cannot map predictions backwards in stage order')
    return remap(labels, context['source_classes'], target['classes'])


def replay_context(dataset, saved_stage, label_space='native'):
    spec = stage_spec(saved_stage)
    if dataset not in ORDER[:saved_stage] or label_space not in ('native', 'revealed'):
        raise ValueError('replay needs a revealed domain and explicit label space')
    classes = manifest()['datasets_classes'][dataset] if label_space == 'native' else spec['classes']
    return dict(version=1, protocol_id=PROTOCOL_ID, dataset=dataset,
                saved_stage=saved_stage, label_space=label_space, source_classes=list(classes))


def replay_to_stage(labels, context, target_stage):
    expected = replay_context(context['dataset'], context['saved_stage'], context['label_space'])
    if context != expected:
        raise ValueError('saved replay vocabulary/protocol mismatch')
    target = stage_spec(target_stage)
    if target_stage <= context['saved_stage']:
        raise ValueError('replay must come from an earlier stage')
    return remap(labels, context['source_classes'], target['classes'])

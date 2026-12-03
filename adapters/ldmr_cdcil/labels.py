"""Explicit vocabulary conversion for the growing-head method ports.

Prediction labels belong to the emitting model's stage, never implicitly to
its current dataset. Replay labels need an explicit saved vocabulary.
"""
import numpy as np
from .contract import manifest, stage_spec


def remap(labels, source_classes, target_classes):
    source, target = list(source_classes), list(target_classes)
    if len(set(source)) != len(source) or len(set(target)) != len(target):
        raise ValueError('vocabularies must contain unique exact names')
    values = np.asarray(labels)
    if values.ndim != 1 or values.dtype.kind not in 'iu':
        raise ValueError('labels must be a one-dimensional integer array')
    if np.any(values < 0) or np.any(values >= len(source)):
        raise ValueError('labels outside source vocabulary')
    index = {name:i for i,name in enumerate(target)}
    names = [source[int(i)] for i in values]
    if any(name not in index for name in names):
        raise ValueError('label class not yet revealed in target vocabulary')
    return np.asarray([index[name] for name in names],dtype=np.int64)


def teacher_to_student(labels, student_stage):
    if not 2 <= student_stage <= 6:
        raise ValueError('teacher transition requires stage 2..6')
    return remap(labels,stage_spec(student_stage-1)['classes'],stage_spec(student_stage)['classes'])


def native_to_stage(labels, dataset, stage):
    data=manifest()
    if dataset not in data['stage_order'][:stage]:
        raise ValueError('dataset has not been revealed')
    return remap(labels,data['datasets_classes'][dataset],stage_spec(stage)['classes'])

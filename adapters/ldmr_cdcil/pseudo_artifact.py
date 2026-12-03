"""Stage-bound offline teacher artifacts, with explicit complete scene coverage.

Raw predictions retain the emitting teacher's labels and native gravity boxes.
Filtering happens against actual current GT in the training pipeline. The caller
supplies the full current training point-path list from the annotation preflight;
empty predictions must still have a record. Diagnostic artifacts cannot train.
"""
import json
from pathlib import Path
import numpy as np
from .contract import PROTOCOL_ID, stage_spec, validate_checkpoint_metadata
from .contexts import prediction_context
from .preflight import sha256
from .methods import method_id, validate_completed


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('duplicate pseudo artifact key')
        result[key] = value
    return result


def _hashes(paths):
    return {str(Path(p).resolve()): sha256(p) for p in paths}


def _verify(mapping, kind):
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError(f'pseudo artifact lacks {kind}')
    for path, digest in mapping.items():
        if not Path(path).is_absolute() or sha256(path) != digest:
            raise ValueError(f'pseudo artifact {kind} changed')


def validate(payload, stage, expected_points, teacher_sha256, *, allow_diagnostic=False,
             verify_inputs=True, teacher_method='fine_tuning'):
    from ldmr_unidet3d.dataset_pseudo import prediction_arrays, dataset_pseudo_policy
    spec = stage_spec(stage)
    if stage == 1:
        raise ValueError('stage1 has no pseudo teacher')
    expected = dict(version=2, protocol_id=PROTOCOL_ID, stage=stage,
        teacher_context=prediction_context(stage-1, [spec['dataset']]),
        teacher_sha256=teacher_sha256, teacher_method=teacher_method,
        teacher_method_id=method_id(teacher_method), coordinates='native_depth_gravity',
        policy=dataset_pseudo_policy(stage))
    if any(payload.get(k) != v for k, v in expected.items()):
        raise ValueError('pseudo artifact vocabulary/protocol/teacher/policy mismatch')
    if type(payload.get('analysis_only')) is not bool:
        raise ValueError('pseudo artifact needs explicit diagnostic status')
    if payload['analysis_only'] and not allow_diagnostic:
        raise ValueError('diagnostic pseudo artifact cannot train a full stage')
    points = [str(Path(p).resolve()) for p in expected_points]
    if len(points) != len(set(points)) or not points:
        raise ValueError('expected training scenes must be unique and nonempty')
    if not payload['analysis_only'] and len(points) != spec['train_scenes']:
        raise ValueError('pseudo artifact must cover the full current training population')
    if any(spec['dataset'] not in Path(p).parts for p in points):
        raise ValueError('pseudo scene outside current native domain')
    records = payload.get('predictions', {})
    if set(records) != set(points) or set(payload.get('points', {})) != set(points):
        raise ValueError('pseudo predictions must cover exactly the expected training scenes')
    for record in records.values():
        prediction_arrays(record, np.arange(len(expected['teacher_context']['source_classes'])))
    for kind in ('points', 'superpoints', 'annotations', 'sources', 'teacher_config'):
        if verify_inputs:
            _verify(payload.get(kind), kind)
        elif not isinstance(payload.get(kind), dict) or not payload[kind]:
            raise ValueError(f'pseudo artifact lacks {kind}')
    return payload


def write(path, stage, predictions, expected_points, checkpoint, teacher_config,
          annotations, superpoints, sources, *, analysis_only=False, teacher_method='fine_tuning'):
    import torch
    from ldmr_unidet3d.dataset_pseudo import prediction_arrays, dataset_pseudo_policy
    spec = stage_spec(stage)
    if stage == 1:
        raise ValueError('stage1 has no pseudo teacher')
    ckpt = torch.load(checkpoint, map_location='cpu')
    if not analysis_only:
        validate_completed(ckpt.get('meta', {}), stage-1, teacher_method)
    state = ckpt['state_dict']
    if (state['decoder.outs_cls.2.weight'].shape[0] != stage_spec(stage-1)['head_rows']
            or any(k.startswith('teacher.') for k in state)):
        raise ValueError('pseudo teacher must be one preceding-stage model')
    context = prediction_context(stage-1, [spec['dataset']])
    normalized = {}
    for key, record in predictions.items():
        key = str(Path(key).resolve())
        if key in normalized:
            raise ValueError('duplicate canonical pseudo scene path')
        boxes, labels, scores = prediction_arrays(record, np.arange(len(context['source_classes'])))
        normalized[key] = dict(boxes=boxes.tolist(), labels=labels.tolist(), scores=scores.tolist())
    payload = dict(version=2, protocol_id=PROTOCOL_ID, stage=stage,
        teacher_context=context, teacher_sha256=sha256(checkpoint),
        teacher_method=teacher_method, teacher_method_id=method_id(teacher_method),
        coordinates='native_depth_gravity', policy=dataset_pseudo_policy(stage),
        analysis_only=analysis_only, predictions=normalized,
        points=_hashes(expected_points), superpoints=_hashes(superpoints),
        annotations=_hashes(annotations), sources=_hashes(sources),
        teacher_config=_hashes([teacher_config]))
    validate(payload, stage, expected_points, payload['teacher_sha256'], allow_diagnostic=analysis_only, teacher_method=teacher_method)
    with Path(path).open('x') as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)
        stream.write('\n')
    return sha256(path)


def load(path, digest, stage, expected_points, teacher_sha256, *, allow_diagnostic=False,
         verify_inputs=True, teacher_method='fine_tuning'):
    if sha256(path) != digest:
        raise ValueError('pseudo artifact changed since configuration')
    payload = json.loads(Path(path).read_text(), object_pairs_hook=_unique)
    return validate(payload, stage, expected_points, teacher_sha256,
                    allow_diagnostic=allow_diagnostic, verify_inputs=verify_inputs, teacher_method=teacher_method)

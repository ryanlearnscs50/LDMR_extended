"""TR3D-specific, stage-bound pseudo artifacts and native target merging.

Shares the method's name-based eligibility/filtering, not UniDet3D's head or
superpoint assumptions. Diagnostic artifacts remain forbidden in full runs.
"""
import hashlib
import json
from pathlib import Path
import numpy as np
from .contract import PROTOCOL_ID, stage_spec, validate_checkpoint_metadata
from .contexts import prediction_context
from .methods import method_contract
from .pseudo_artifact import _hashes, _verify, _unique
from .preflight import sha256
from .method_inference import select_pseudo

READOUT = dict(nms_pre=1000, iou_thr=.5, score_thr=.01)


def method_id(method):
    contract = dict(detector='tr3d', shared_method=method_contract(method),
        head='sigmoid_no_background', initialization='fresh_TR3D_stage1',
        boxes='native_depth_gravity_rotated', readout=READOUT)
    return hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()


def validate_teacher(checkpoint, stage, method, diagnostic=False):
    from .tr3d_transition import HEAD_W, HEAD_B
    state = checkpoint['state_dict']
    n = len(stage_spec(stage)['classes'])
    if (state[HEAD_W].ndim != 2 or state[HEAD_W].shape[1] != n
            or state[HEAD_B].shape != (1,n) or any(k.startswith('teacher.') for k in state)):
        raise ValueError('TR3D teacher must be one preceding-stage sigmoid model')
    if not diagnostic:
        meta = checkpoint.get('meta', {})
        if (meta.get('analysis_only') or meta.get('initialization_only')
                or meta.get('cdcil_detector') != 'tr3d'
                or meta.get('cdcil_method') != method
                or meta.get('cdcil_method_id') != method_id(method)):
            raise ValueError('teacher is not a completed aligned TR3D method')
        if method=='ldmr':
            from .ldmr_method import exposure
            expected=exposure(stage,meta.get('cdcil_replay_seats'))
            if (meta.get('cdcil_protocol_id')!=PROTOCOL_ID or meta.get('cdcil_stage')!=stage
                    or meta.get('epoch')!=stage_spec(stage)['epochs']
                    or meta.get('iter')!=expected['optimizer_steps'] or meta.get('cdcil_exposure')!=expected):
                raise ValueError('TR3D LDMR completion differs from explicit replay exposure')
        else:
            validate_checkpoint_metadata(dict(meta, cdcil_method='fine_tuning'), stage)


def validate(payload, stage, points, teacher_sha256, *, teacher_method='fine_tuning',
             allow_diagnostic=False, verify_inputs=True):
    from ldmr_unidet3d.dataset_pseudo import prediction_arrays, dataset_pseudo_policy
    spec = stage_spec(stage)
    if stage == 1: raise ValueError('stage1 has no teacher')
    expected = dict(version=1, detector='tr3d', protocol_id=PROTOCOL_ID, stage=stage,
        teacher_context=prediction_context(stage-1, [spec['dataset']]),
        teacher_sha256=teacher_sha256, teacher_method=teacher_method,
        teacher_method_id=method_id(teacher_method), coordinates='native_depth_gravity',
        teacher_input_fields=['points'], readout=READOUT, policy=dataset_pseudo_policy(stage))
    if any(payload.get(k) != v for k,v in expected.items()):
        raise ValueError('TR3D pseudo detector/protocol/teacher/policy mismatch')
    if type(payload.get('analysis_only')) is not bool or (payload['analysis_only'] and not allow_diagnostic):
        raise ValueError('diagnostic pseudo artifact cannot train a full stage')
    points = [str(Path(p).resolve()) for p in points]
    if not points or len(set(points)) != len(points):
        raise ValueError('pseudo scenes must be unique and nonempty')
    if not payload['analysis_only'] and len(points) != spec['train_scenes']:
        raise ValueError('pseudo artifact must cover full native training population')
    if any(spec['dataset'] not in Path(p).parts for p in points):
        raise ValueError('pseudo scene outside current native domain')
    if set(payload.get('predictions',{})) != set(points) or set(payload.get('points',{})) != set(points):
        raise ValueError('pseudo predictions must cover exact training scenes')
    for record in payload['predictions'].values():
        prediction_arrays(record, np.arange(len(stage_spec(stage-1)['classes'])))
    for kind in ('points','annotations','sources','teacher_config'):
        if verify_inputs: _verify(payload.get(kind),kind)
        elif not isinstance(payload.get(kind),dict) or not payload[kind]:
            raise ValueError('pseudo artifact lacks '+kind)
    return payload


def write(path, stage, predictions, points, checkpoint, config, annotations, sources,
          *, analysis_only=False, teacher_method='fine_tuning'):
    import torch
    from ldmr_unidet3d.dataset_pseudo import prediction_arrays, dataset_pseudo_policy
    if stage == 1: raise ValueError('stage1 has no teacher')
    validate_teacher(torch.load(checkpoint,map_location='cpu'),stage-1,teacher_method,analysis_only)
    normalized = {}
    for p,record in predictions.items():
        key = str(Path(p).resolve())
        if key in normalized: raise ValueError('duplicate canonical pseudo scene')
        boxes,labels,scores = prediction_arrays(record,np.arange(len(stage_spec(stage-1)['classes'])))
        normalized[key] = dict(boxes=boxes.tolist(),labels=labels.tolist(),scores=scores.tolist())
    payload = dict(version=1,detector='tr3d',protocol_id=PROTOCOL_ID,stage=stage,
        teacher_context=prediction_context(stage-1,[stage_spec(stage)['dataset']]),
        teacher_sha256=sha256(checkpoint),teacher_method=teacher_method,
        teacher_method_id=method_id(teacher_method),coordinates='native_depth_gravity',
        teacher_input_fields=['points'],readout=READOUT,policy=dataset_pseudo_policy(stage),
        analysis_only=analysis_only,predictions=normalized,points=_hashes(points),
        annotations=_hashes(annotations),sources=_hashes(sources),teacher_config=_hashes([config]))
    validate(payload,stage,points,payload['teacher_sha256'],teacher_method=teacher_method,
             allow_diagnostic=analysis_only)
    with Path(path).open('x') as stream: json.dump(payload,stream,indent=2,allow_nan=False)
    return sha256(path)


def load(path, digest, stage, points, teacher_sha256, *, teacher_method='fine_tuning',
         allow_diagnostic=False):
    if sha256(path) != digest: raise ValueError('TR3D pseudo artifact changed')
    return validate(json.loads(Path(path).read_text(),object_pairs_hook=_unique),stage,points,
        teacher_sha256,teacher_method=teacher_method,allow_diagnostic=allow_diagnostic)


def merge(payload, stage, path, boxes, labels):
    """Append gravity-frame targets before native spatial augmentation."""
    selected = select_pseudo(payload['predictions'][str(Path(path).resolve())], boxes,
                             payload['teacher_context'], stage)
    extra = selected['boxes']
    if extra.shape[1] == 6: extra = np.column_stack((extra,np.zeros(len(extra),dtype=np.float32)))
    return np.concatenate((boxes,extra)), np.concatenate((labels,selected['labels'])), len(extra)

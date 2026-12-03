"""Validate completed aligned LD evidence before original bank selection.

This module is usable from the legacy bank environment: no modern model imports.
"""
from copy import deepcopy
import json
from pathlib import Path
import torch
from .contract import PROTOCOL_ID, stage_spec
from .ld_context import validate_context
from .learning_dynamics import scoring_protocol, review_weights_for_paths
from ldmr_unidet3d.sequence import sha256, verify_hashes


def load(directory, stage, digest, *, allow_diagnostic=False, expected_steps=None, detector="unidet3d"):
    from ldmr_unidet3d.dataset_collection import load_dataset_collection
    from ldmr_unidet3d.reviewing import review_boundaries
    directory=Path(directory).resolve()
    verify_hashes({str(directory/'complete.json'):digest},'aligned LD completion')
    complete=json.loads((directory/'complete.json').read_text())
    context=json.loads((directory/'context.json').read_text())
    if complete.get('detector','unidet3d')!=detector or complete.get('cdcil_protocol_id')!=PROTOCOL_ID:
        raise ValueError('historical LD collection is not aligned evidence')
    full_steps=review_boundaries(stage_spec(stage)['epochs'])
    steps=full_steps if expected_steps is None else list(expected_steps)
    if steps!=full_steps and (not allow_diagnostic or context.get('diagnostic_scene_limit') is None):
        raise ValueError('short LD schedules cannot update full banks')
    if len(steps)<2 or steps[0]!=0 or any(type(s) is not int or s<0 for s in steps) or sorted(set(steps))!=steps:
        raise ValueError('invalid LD observation boundaries')
    plan=deepcopy(context); plan['expected_steps']=full_steps
    if detector=='tr3d':
        from .tr3d_ld import validate_context as validate_native
        validate_native(plan,stage,allow_diagnostic=allow_diagnostic)
    else:
        validate_context(plan,stage,allow_diagnostic=allow_diagnostic,detector=detector)
    result=load_dataset_collection(directory,scoring_protocol(),stage,expected_steps=steps,
        expected_complete_sha256=digest,allow_diagnostic=allow_diagnostic)
    for step,(path,checkpoint_digest) in zip(steps,complete['checkpoints'].items()):
        meta=torch.load(path,map_location='cpu')['meta']
        if (meta.get('cdcil_detector','unidet3d')!=detector or meta.get('cdcil_protocol_id')!=PROTOCOL_ID or meta.get('cdcil_stage')!=stage
                or meta.get('cdcil_method')!='ldmr_observation' or meta.get('epoch')!=step
                or meta.get('measurement_context_sha256')!=complete['measurement_sha256']
                or meta.get('analysis_only')!=(context['diagnostic_scene_limit'] is not None)):
            raise ValueError('LD observation checkpoint differs from aligned measurement receipt')
    expected_names={f'review_{step}.json' for step in steps[1:-1]} if stage>1 else set()
    reviews=complete.get('aligned_reviews',{})
    if set(reviews)!=expected_names:
        raise ValueError('aligned LD collection is missing review decisions')
    if reviews:
        verify_hashes({str(directory/n):h for n,h in reviews.items()},'aligned review artifacts')
    expected_paths={s['lidar_path'] for s in context['seats'] if s['save_stage']<stage}
    if len(context.get('replay_ids',[]))!=len(expected_paths) or set(context.get('replay_ids',[]))!=expected_paths:
        raise ValueError('aligned measured seats differ from saved sampler identities')
    for k,step in enumerate(steps[1:-1] if stage>1 else []):
        prefix=steps[:k+2]
        weights=review_weights_for_paths(result['snapshots'][:k+2],context,prefix)
        expected=dict(review_k=k,weights_by_id=weights,exposure=context['replay_exposure'],
                      steps=prefix,measurement_sha256=complete['measurement_sha256'])
        if json.loads((directory/f'review_{step}.json').read_text())!=expected:
            raise ValueError('aligned review decision differs from original LD-drop weights')
    verify_hashes({str(directory/'complete.json'):digest},'aligned LD completion')
    return result

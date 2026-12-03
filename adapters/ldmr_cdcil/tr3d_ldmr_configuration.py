"""Compose native pseudo, sealed replay and online LD for TR3D LDMR."""
from copy import deepcopy
import json
from pathlib import Path
from .contract import stage_spec
from .bank import replay_seats
from .tr3d_configuration import stage_config
from .tr3d_pseudo import method_id
from .tr3d_ld import validate_context
from .preflight import sha256
from .ldmr_method import exposure


def configure(cfg,base,exports,upstream,context,*,artifact_options=None,bank=None):
    from mmdet3d.datasets import build_dataset
    from . import tr3d_replay
    cfg=deepcopy(cfg);stage=cfg['cdcil']['stage']
    if cfg['cdcil']['detector']!='tr3d' or cfg['cdcil']['method']!='fine_tuning':
        raise ValueError('LDMR requires aligned TR3D input config')
    if sha256(context['path'])!=context['sha256']:raise ValueError('LD context changed')
    plan=json.loads(Path(context['path']).read_text());validate_context(plan,stage)
    seats=[]
    if stage>1:
        if not bank or not artifact_options or artifact_options.get('teacher_method')!='ldmr' or artifact_options.get('allow_diagnostic'):
            raise ValueError('LDMR needs its own completed teacher and sealed bank')
        seats=replay_seats(bank['path'],stage-1,bank['sha256'],detector='tr3d')
        current=dict(cfg['data']['train'],pseudo_options=deepcopy(artifact_options))
        templates=[]
        for saved in sorted({s['context']['saved_stage'] for s in seats}):
            context_saved=next(s['context'] for s in seats if s['context']['saved_stage']==saved)
            source=stage_config(base,exports,upstream,saved,cfg['work_dir'],previous='unused' if saved>1 else None,workers=0)
            templates.append(dict(source['data']['train'],type='CDCILTR3DReplaySource',target_stage=stage,context=context_saved))
        cfg['data']['train']=dict(type='CDCILTR3DReplayDataset',current=current,replay_templates=templates,seats=seats,stage=stage)
    elif bank or artifact_options:raise ValueError('stage1 has neither teacher nor replay')
    if {s['lidar_path'] for s in plan['seats'] if s['save_stage']<stage}!={s['lidar_path'] for s in seats}:
        raise ValueError('LD context differs from sealed replay seats')
    build_dataset(cfg['data']['train'])
    cfg['custom_hooks'].append(dict(type='TR3DLDReviewHook',context_path=context['path'],context_sha256=context['sha256']))
    cfg['cdcil'].update(method='ldmr',method_id=method_id('ldmr'),bank=bank,ld_context=context,
        exposure=exposure(stage,len(seats)),readiness='training_only_evaluation_pending')
    return cfg

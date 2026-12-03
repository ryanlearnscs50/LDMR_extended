"""Bind full TR3D pseudo targets without changing partitions or current GT."""
from copy import deepcopy
from .tr3d_pseudo import method_id


def configure(cfg, artifact_options=None, *, method='pseudo', object_bank=None):
    cfg=deepcopy(cfg)
    stage=cfg['cdcil']['stage']
    if cfg['cdcil']['detector']!='tr3d' or cfg['cdcil']['method']!='fine_tuning':
        raise ValueError('pseudo configuration requires aligned TR3D FT input')
    if (stage>1)!=bool(artifact_options):
        raise ValueError('later pseudo stages require their own preceding teacher')
    if method not in ('pseudo', 'tr3d_obj'):
        raise ValueError('unexpected pseudo supervision method')
    if (object_bank is not None) != (method == 'tr3d_obj' and stage > 1):
        raise ValueError('later tr3d_obj stages require a sealed preceding object bank')
    if object_bank is not None:
        from .contract import stage_spec
        from .learning_dynamics import scoring_protocol
        from ldmr_tr3d.dataset_objects import attach_objects
        spec = stage_spec(stage)
        cfg['custom_imports']['imports'].append('ldmr_tr3d.dataset_objects')
        attach_objects(cfg['data']['train']['pipeline'], object_bank, stage,
                       spec['classes'], spec['dataset'], scoring_protocol().identity)
    if stage>1:
        if artifact_options.get('allow_diagnostic',False) or artifact_options.get('teacher_method')!=method:
            raise ValueError('production pseudo requires completed own-method teacher')
        from mmdet3d.datasets import build_dataset
        from . import tr3d_dataset, tr3d_transforms
        cfg['data']['train']['pseudo_options']=deepcopy(artifact_options)
        # Dataset reader verifies full population, input hashes and stage context.
        build_dataset(cfg['data']['train'])
    cfg['cdcil'].update(method=method, method_id=method_id(method),
                        extra_memory='objects' if method == 'tr3d_obj' else 'none')
    if method == 'tr3d_obj':
        cfg['cdcil']['object_bank'] = deepcopy(object_bank)
    return cfg

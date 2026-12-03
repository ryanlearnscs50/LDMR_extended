"""Attach tested pseudo targets to a reference stage, preserving its recipe."""
from copy import deepcopy
from pathlib import Path
from .contract import stage_spec
from .methods import method_id


def current_training_points(cfg):
    """Enumerate the full population, not the per-epoch partition length."""
    from mmengine.registry import init_default_scope
    from mmdet3d.registry import DATASETS
    import unidet3d, incremental
    init_default_scope('mmdet3d')
    dataset = DATASETS.build(cfg.train_dataloader.dataset)
    paths = []
    for child in dataset.datasets:
        n = len(child.data_address) if child.serialize_data else len(child.data_list)
        paths.extend(str(Path(child.get_data_info(i)['lidar_points']['lidar_path']).resolve()) for i in range(n))
    spec = stage_spec(cfg.cdcil.stage)
    if len(paths) != spec['train_scenes'] or len(set(paths)) != len(paths):
        raise ValueError('current training population differs from reference')
    return paths


def attach_targets(cfg, artifact_options=None, *, teacher_method='pseudo'):
    from .pseudo_artifact import load
    from .pseudo_targets import box_pseudo_pipeline
    from .mask_pseudo import mask_pseudo_pipeline
    cfg = deepcopy(cfg)
    stage = cfg.cdcil.stage
    if cfg.cdcil.method != 'fine_tuning':
        raise ValueError('pseudo configuration must start from an unchanged reference stage')
    if (stage > 1) != bool(artifact_options):
        raise ValueError('later pseudo stage requires its verified teacher artifact')
    if stage > 1:
        if artifact_options.get('stage') != stage or artifact_options.get('allow_diagnostic', False):
            raise ValueError('full pseudo stage requires matching non-diagnostic artifact')
        if teacher_method not in ('pseudo', 'ldmr', 'tr3d_obj') or artifact_options.get('teacher_method') != teacher_method:
            raise ValueError('pseudo targets require the requested method preceding stage')
        load(artifact_options['path'], artifact_options['artifact_sha256'], stage,
             artifact_options['expected_points'], artifact_options['teacher_sha256'], teacher_method=teacher_method)
        if stage == 3:
            cfg.model.type = 'CDCILMaskPseudoUniDet3D'
            cfg.model.cdcil_stage = stage
            cfg.custom_imports.imports.append('ldmr_cdcil.mask_pseudo')
        else:
            cfg.custom_imports.imports.append('ldmr_cdcil.pseudo_targets')
        current = stage_spec(stage)['dataset']
        slot = cfg.model.decoder.datasets.index(current)
        for entry in cfg.train_dataloader.dataset.datasets:
            entry.pipeline = (mask_pseudo_pipeline(entry.pipeline, artifact_options) if stage == 3 else
                              box_pseudo_pipeline(entry.pipeline, artifact_options,
                                                  bbox_by_mask=cfg.model.bbox_by_mask[slot]))
    return cfg


def configure(cfg, artifact_options=None):
    cfg = attach_targets(cfg, artifact_options)
    stage = cfg.cdcil.stage
    cfg.custom_hooks = [dict(type='PseudoCDCILCheckpointHook', stage=stage)
                        if h['type']=='ReferenceCDCILCheckpointHook' else h for h in cfg.custom_hooks]
    cfg.cdcil.pop('pending_method', None)
    cfg.cdcil.update(method='pseudo', method_id=method_id('pseudo'), extra_memory='none')
    return cfg


def configure_objects(cfg, artifact_options, bank):
    """Use the current partition with old object GT in the revealed label space."""
    from .learning_dynamics import scoring_protocol
    from ldmr_unidet3d.dataset_objects import load_bank
    cfg = attach_targets(cfg, artifact_options, teacher_method='tr3d_obj')
    stage = cfg.cdcil.stage
    if (stage > 1) != bool(bank):
        raise ValueError('object replay needs exactly the preceding stage bank')
    if bank:
        protocol_id = scoring_protocol().identity
        if load_bank(bank, stage - 1)['protocol_id'] != protocol_id:
            raise ValueError('object bank differs from the native six-domain vocabulary')
        spec = stage_spec(stage)
        for entry in cfg.train_dataloader.dataset.datasets:
            kinds = [s['type'] for s in entry.pipeline]
            anchor = 'RemapToRevealedClasses' if stage == 3 else 'CDCILMergePseudoBoxes'
            index = kinds.index(anchor)
            if 'PointSample_' in kinds:
                index = max(index, kinds.index('PointSample_'))
            entry.pipeline.insert(index + 1, dict(type='DatasetInsertObjects',
                bank=bank, stage=stage, class_names=spec['classes'],
                target_domain=spec['dataset'], mask_targets=(stage == 3), protocol_id=protocol_id))
        cfg.custom_imports.imports.append('ldmr_unidet3d.dataset_transforms')
    cfg.custom_hooks = [dict(type='ObjectCDCILCheckpointHook', stage=stage)
                        if h['type'] == 'ReferenceCDCILCheckpointHook' else h for h in cfg.custom_hooks]
    cfg.cdcil.pop('pending_method', None)
    cfg.cdcil.update(method='tr3d_obj', method_id=method_id('tr3d_obj'),
                     extra_memory='prior_native_object_crops', bank=bank)
    return cfg

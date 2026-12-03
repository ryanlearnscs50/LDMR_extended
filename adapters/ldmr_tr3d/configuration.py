"""Adapt the original TR3D SUN rotated-box config for native dataset increments."""
from copy import deepcopy
from pathlib import Path

from ldmr_unidet3d.dataset_protocol import DATASET_ORDER, DatasetIncrementalProtocol


def validate_checkpoint_method(meta, expected):
    # Historical runs may lack the method tag. Object replay always writes it.
    recorded = meta.get('dataset_incremental_method')
    if (recorded is not None or expected == 'tr3d_obj') and recorded != expected:
        raise ValueError('TR3D checkpoint replay method differs from the configuration')


def dataset_stage_config(base, protocol, exports, stage, work_dir, epochs=12,
                         batch_size=16, workers=2, repeats=15, previous_checkpoint=None,
                         method='fine_tuning', pseudo_path=None, object_bank=None):
    seen = protocol.seen_datasets(stage)
    current = seen[-1]
    if method not in ('fine_tuning', 'pseudo', 'joint', 'tr3d_obj'):
        raise ValueError('unsupported TR3D dataset method')
    if bool(pseudo_path) != (method in ('pseudo', 'tr3d_obj') and stage > 1):
        raise ValueError('later TR3D pseudo stages require an artifact; other stages cannot use one')
    if (object_bank is not None) != (method == 'tr3d_obj' and stage > 1):
        raise ValueError('later tr3d_obj stages require a sealed preceding object bank')
    if method == 'joint' and (stage != 6 or previous_checkpoint or pseudo_path):
        raise ValueError('joint training requires all six domains from fresh initialization')
    if method != 'joint' and (stage > 1) != bool(previous_checkpoint):
        raise ValueError('TR3D stage 2+ needs its preceding full checkpoint')
    if min(epochs, batch_size, repeats) < 1 or workers < 0:
        raise ValueError('invalid TR3D schedule')
    cfg = deepcopy(base)
    classes = list(protocol.global_classes)
    # Preserve the reference SUN level assignments wherever names match. New
    # names default to level zero; no future-domain data determines levels.
    reference_levels = dict(zip(base['class_names'], base['label2level']))
    cfg['class_names'] = classes
    cfg['model']['head']['n_classes'] = len(classes)
    cfg['model']['head']['assigner']['label2level'] = [reference_levels.get(n, 0) for n in classes]
    cfg['model']['head']['train_cfg']['enable_class_masking'] = False
    cfg['custom_imports'] = dict(imports=['ldmr_tr3d.dataset', 'ldmr_tr3d.hooks',
                                          'ldmr_tr3d.finite_optimizer'])
    cfg['optimizer_config'] = dict(cfg['optimizer_config'], type='FiniteOptimizerHook')
    cfg['work_dir'] = str(work_dir)
    cfg['load_from'] = str(previous_checkpoint) if previous_checkpoint else None
    cfg['resume_from'] = None
    cfg['runner']['max_epochs'] = epochs
    cfg['lr_config']['step'] = [m for m in base['lr_config']['step'] if m < epochs] or [max(1, epochs - 1)]
    cfg['data']['samples_per_gpu'] = batch_size
    cfg['data']['workers_per_gpu'] = workers
    common = dict(type='DatasetIncremental3DDataset', classes=classes,
                  filter_empty_gt=True)
    train_pipeline = deepcopy(base['train_pipeline'])
    test_pipeline = deepcopy(base['test_pipeline'])
    # Same native legacy transforms; ScanNet records carry their matrix and
    # every other domain carries identity. Ground truth is already aligned.
    train_pipeline.insert(1, dict(type='GlobalAlignment', rotation_axis=2))
    test_pipeline.insert(1, dict(type='GlobalAlignment', rotation_axis=2))
    def update_classes(pipeline):
        index = 0
        while index < len(pipeline):
            transform = pipeline[index]
            if transform['type'] == 'DefaultFormatBundle3D':
                transform['class_names'] = classes
                # Use the carrier's native RGB units for the object recipe,
                # including mixed-domain validation and incoming-domain teachers.
                color_transform = ('NormalizeNativeDatasetColor' if method == 'tr3d_obj'
                                   else 'NormalizePointsColor')
                pipeline.insert(index, dict(type=color_transform, color_mean=None))
                index += 1
            update_classes(transform.get('transforms', []))
            index += 1
    update_classes(train_pipeline)
    update_classes(test_pipeline)
    cfg['data']['train'] = dict(type='RepeatDataset', times=repeats,
        dataset=dict(common, ann_files=[exports[d]['train'] for d in (seen if method == 'joint' else (current,))], pipeline=train_pipeline))
    if object_bank is not None:
        from .dataset_objects import attach_objects
        cfg['custom_imports']['imports'].append('ldmr_tr3d.dataset_objects')
        attach_objects(train_pipeline, object_bank, stage, classes, current, protocol.identity)
    if pseudo_path:
        from ldmr_unidet3d.sequence import sha256
        from ldmr_unidet3d.dataset_pseudo import load_dataset_pseudo
        teacher_hash = sha256(previous_checkpoint)
        load_dataset_pseudo(pseudo_path, protocol, stage, teacher_hash, teacher_backbone='TR3D')
        cfg['data']['train']['dataset'].update(pseudo_path=str(pseudo_path), pseudo_stage=stage,
            teacher_sha256=teacher_hash, pseudo_sha256=sha256(pseudo_path))
    cfg['data']['val'] = dict(common, ann_files=[exports[d]['val'] for d in seen],
                            pipeline=test_pipeline, test_mode=True)
    cfg['data']['test'] = deepcopy(cfg['data']['val'])
    cfg['evaluation'] = dict(interval=1, metric='mAP')
    cfg['checkpoint_config']['meta'] = dict(dataset_incremental_protocol_id=protocol.identity,
        dataset_incremental_stage=stage, dataset_incremental_method=method, CLASSES=classes)
    cfg.setdefault('custom_hooks', []).append(dict(type='DatasetIncrementalTR3DHook',
        protocol_id=protocol.identity, stage=stage, checkpoint_path=cfg['load_from'], joint=method == 'joint'))
    cfg['dataset_incremental'] = dict(protocol_id=protocol.identity, stage=stage,
        method=method, current_dataset=None if method == 'joint' else current, seen_datasets=list(seen),
        bbox_policy='native_gravity_boxes; rotated_TR3D_head; yaw_zero_for_axis_aligned',
        assignment_policy='original_SUN_name_levels; unknown_names_level_zero',
        global_classes=classes)
    return cfg

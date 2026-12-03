"""Native UniDet3D fine-tuning stages without joint-training data leakage."""
from copy import deepcopy
from pathlib import Path

from .dataset_protocol import DATASET_ORDER, DatasetIncrementalProtocol, native_dataset_from_path

INDEXED_DATASETS = dict(ScanNetDetDataset='IncrementalScanNet',
    S3DISSegDetDataset='IncrementalS3DIS', MultiScan_='IncrementalMultiScan',
    ThreeRScan_='Incremental3RScan', Scannetpp_='IncrementalScanNetPP',
    ARKitScenesOfflineDataset='IncrementalARKitScenes')


def protocol_from_config(base):
    decoder = base['model']['decoder']
    return DatasetIncrementalProtocol(dict(zip(decoder['datasets'], decoder['datasets_classes'])))


def dataset_stage_config(base, stage, roots, work_dir, epochs, batch_size=8,
                         workers=2, validation_interval=1, previous_checkpoint=None,
                         method='fine_tuning', target_mode='native', pseudo_path=None, object_bank=None):
    """Train only one domain; evaluate all domains learned up to this stage.

    Keep the native full union classifier and native six-dataset geometry slots
    fixed across stages. Only training data availability changes. This permits
    exact weight transfer without sorting/expansion errors and uses no future
    samples. All native label names and per-dataset loss settings are retained.
    """
    protocol = protocol_from_config(base)
    seen = protocol.seen_datasets(stage)
    current = seen[-1]
    use_pseudo = method in ('pseudo', 'tr3d_obj')
    if bool(object_bank) != (method == 'tr3d_obj' and stage > 1):
        raise ValueError('later object stages require the preceding object bank')
    if method not in ('fine_tuning', 'pseudo', 'tr3d_obj', 'joint') or target_mode not in ('native', 'boxes'):
        raise ValueError('unsupported dataset method or targets')
    if use_pseudo and target_mode != 'boxes':
        raise ValueError('dataset pseudo labels require explicit box/distance targets')
    if bool(pseudo_path) != (use_pseudo and stage > 1):
        raise ValueError('later pseudo stages require an artifact; other stages cannot use one')
    if method == 'joint' and (stage != 6 or previous_checkpoint or pseudo_path):
        raise ValueError('joint training requires all six domains from fresh initialization')
    if method != 'joint' and (stage > 1) != bool(previous_checkpoint):
        raise ValueError('stage 2+ needs its previous checkpoint; stage 1 has none')
    if set(roots) != set(DATASET_ORDER):
        raise ValueError('provide roots for all six datasets')
    if (any(type(n) is not int or n < 1 for n in (epochs, batch_size, validation_interval))
            or type(workers) is not int or workers < 0 or epochs % validation_interval):
        raise ValueError('invalid epochs, batch, workers or validation interval')
    cfg = deepcopy(base)
    cfg['custom_imports'] = dict(imports=['unidet3d', 'ldmr_unidet3d.dataset_host'])
    cfg['model']['type'] = 'DatasetIncrementalUniDet3D'
    cfg['model']['criterion']['matcher']['type'] = 'LDMRUniMatcher'
    if target_mode == 'boxes':
        cfg['model']['bbox_by_mask'] = [False] * len(cfg['model']['decoder']['datasets'])
        cfg['model']['target_by_distance'] = [True] * len(cfg['model']['decoder']['datasets'])
    pseudo_options = None
    if use_pseudo:
        from .dataset_pseudo import training_classes, load_dataset_pseudo
        from .sequence import sha256
        decoder = cfg['model']['decoder']
        decoder['type'] = 'DatasetIncrementalEncoder'
        decoder['training_datasets_classes'] = [training_classes(protocol, stage, d) for d in decoder['datasets']]
        if pseudo_path:
            digest = sha256(previous_checkpoint)
            load_dataset_pseudo(pseudo_path, protocol, stage, digest,
                                teacher_method='tr3d_obj' if method == 'tr3d_obj' else None)
            pseudo_options = dict(type='DatasetMergePseudoBoxes', path=str(pseudo_path),
                classes={d: list(n) for d, n in protocol.classes.items()}, stage=stage,
                teacher_sha256=digest, artifact_sha256=sha256(pseudo_path))
    cfg['work_dir'] = str(work_dir)
    cfg['load_from'] = str(previous_checkpoint) if previous_checkpoint else None
    cfg['resume'] = False
    cfg['train_cfg'] = dict(type='EpochBasedTrainLoop', max_epochs=epochs,
                            val_interval=validation_interval)
    cfg['param_scheduler'] = dict(type='PolyLR', begin=0, end=epochs, power=.9, by_epoch=True)
    cfg.setdefault('default_hooks', {}).setdefault('checkpoint', {}).update(
        interval=validation_interval, save_last=True, max_keep_ckpts=2)
    for split in ('train', 'val'):
        datasets = []
        for original in base[split + '_dataloader']['dataset']['datasets']:
            item = deepcopy(original)
            dataset = native_dataset_from_path(item['data_root'])
            if dataset not in ((current,) if split == 'train' and method != 'joint' else seen):
                continue
            root = str(Path(roots[dataset]).absolute())
            if native_dataset_from_path(root) != dataset:
                raise ValueError('namespace roots with their native dataset name')
            item['data_root'] = root
            if item['type'] in INDEXED_DATASETS:
                item['type'] = INDEXED_DATASETS[item['type']]
            # Joint-training partitions balance dataset sizes; an increment
            # trains on its entire official training partition instead.
            item.pop('partition', None)
            if split == 'train' and target_mode == 'boxes':
                insertion = None
                if object_bank:
                    insertion = dict(type='DatasetInsertObjects', bank=object_bank, stage=stage,
                                     class_names=training_classes(protocol, stage, current),
                                     target_domain=current, protocol_id=protocol.identity)
                item['pipeline'] = _box_pipeline(item['pipeline'], pseudo_options, insertion)
            datasets.append(item)
        covered = {native_dataset_from_path(d['data_root']) for d in datasets}
        expected = {current} if split == 'train' and method != 'joint' else set(seen)
        if covered != expected:
            raise ValueError(f'{split} native configuration lacks required datasets')
        loader = cfg[split + '_dataloader']
        loader.update(batch_size=batch_size if split == 'train' else 1,
                      num_workers=workers, persistent_workers=workers > 0,
                      drop_last=False)
        loader['dataset'] = dict(type='ConcatDataset_', datasets=datasets)
    cfg['test_dataloader'] = deepcopy(cfg['val_dataloader'])
    decoder = cfg['model']['decoder']
    classes = dict(zip(decoder['datasets'], decoder['datasets_classes']))
    cfg['val_evaluator'] = dict(type='IndoorMetric_', datasets=list(seen),
        datasets_classes=[classes[d] for d in seen], iou_thr=[.25, .5])
    cfg['test_evaluator'] = deepcopy(cfg['val_evaluator'])
    cfg['dataset_incremental'] = dict(protocol_id=protocol.identity, stage=stage,
        method=method, target_mode=target_mode, current_dataset=None if method == 'joint' else current, seen_datasets=list(seen),
        classifier_policy='fixed_native_exact_name_union',
        global_classes=list(protocol.global_classes))
    if method == 'tr3d_obj':
        cfg['dataset_incremental'].update(memory_mode='object', previous_object_bank=object_bank)
    cfg.setdefault('custom_hooks', []).append(dict(type='DatasetIncrementalCheckpointHook',
        protocol_id=protocol.identity, stage=stage, checkpoint_path=cfg['load_from'], joint=method == 'joint'))
    if method == 'tr3d_obj':
        cfg['custom_hooks'][-1]['method'] = method
    return cfg


def _box_pipeline(native, pseudo_options, insertion=None):
    """Reuse native transforms; construct/merge boxes before affine transforms."""
    mappings = [deepcopy(t) for t in native if t['type'] in (
        'PointDetClassMappingScanNet', 'PointDetClassMappingS3DIS')]
    boundary = {'RandomFlip3D', 'GlobalRotScaleTrans', 'NormalizePointsColor_', 'Pack3DDetInputs_'}
    if insertion:
        boundary.add('DenormalizePointsColor')
        for mapper in mappings:
            if mapper['type'] == 'PointDetClassMappingS3DIS':
                mapper['type'] = 'DatasetReplayS3DISMapping'
    pipeline = []
    added = False
    for original in native:
        kind = original['type']
        if kind == 'ElasticTransfrom' or kind in ('PointDetClassMappingScanNet', 'PointDetClassMappingS3DIS'):
            continue
        if not added and kind in boundary:
            pipeline += mappings
            if mappings:
                pipeline.append(dict(type='DatasetBoxesFromMasks'))
            if pseudo_options:
                pipeline.append(deepcopy(pseudo_options))
            if insertion:
                pipeline.append(deepcopy(insertion))
            added = True
        transform = deepcopy(original)
        if kind == 'Pack3DDetInputs_':
            transform['keys'] = ['points', 'gt_bboxes_3d', 'gt_labels_3d', 'sp_pts_mask']
            # Keep the native routing metadata and the supervision receipt.
            transform['meta_keys'] = ['lidar_path', 'sample_idx', 'axis_align_matrix',
                                      'dataset_pseudo_count']
            if insertion:
                transform['meta_keys'].append('dataset_inserted_count')
        pipeline.append(transform)
    if not added:
        raise ValueError('native pipeline lacks a box insertion boundary')
    return pipeline

"""Config composition helpers for the incremental experiments.

Everything is derived from the shipped joint config (single source of truth
for pipelines, flags and hypers): we load it with mmengine, extract the
per-dataset canonical settings, and re-compose train / eval configs per
stage. Shipped config files are never modified.
"""
import copy
import os.path as osp

from mmengine import Config

from .manifest import get_manifest

REPO = osp.dirname(osp.dirname(osp.abspath(__file__)))
JOINT_CONFIG = osp.join(
    REPO, 'configs',
    'unidet3d_1xb8_scannet_s3dis_multiscan_3rscan_scannetpp_arkitscenes.py')
BACKBONE_CKPT = 'work_dirs/tmp/oneformer3d_1xb4_scannet.pth'


def load_joint_cfg():
    return Config.fromfile(JOINT_CONFIG)


def _entry_dataset_name(entry, names):
    parts = entry['data_root'].strip('/').split('/')
    for name in names:
        if name in parts:
            return name
    raise ValueError(f"cannot infer dataset for data_root "
                     f"{entry['data_root']}")


def dataset_registry(cfg=None):
    """Extract per-dataset canonical settings from the joint config.

    Returns {name: dict(flags..., train_entries=[...], val_entry=...)} where
    flags are keyed as in the model config.
    """
    cfg = cfg or load_joint_cfg()
    names = list(cfg.model.decoder.datasets)
    reg = {}
    for i, name in enumerate(names):
        reg[name] = dict(
            classes=list(cfg.model.decoder.datasets_classes[i]),
            bbox_by_mask=cfg.model.bbox_by_mask[i],
            target_by_distance=cfg.model.target_by_distance[i],
            use_superpoints=cfg.model.use_superpoints[i],
            fast_nms=cfg.model.fast_nms[i],
            angles=cfg.model.decoder.angles[i],
            iou_thr=cfg.model.test_cfg.iou_thr[i],
            topk=cfg.model.criterion.topk[i],
            dataset_weight=cfg.model.criterion.datasets_weights[i],
            train_entries=[],
            val_entry=None,
        )
    for entry in cfg.train_dataloader.dataset.datasets:
        name = _entry_dataset_name(entry, names)
        reg[name]['train_entries'].append(copy.deepcopy(entry))
    for entry in cfg.val_dataloader.dataset.datasets:
        name = _entry_dataset_name(entry, names)
        assert reg[name]['val_entry'] is None
        reg[name]['val_entry'] = copy.deepcopy(entry)
    return reg


def build_model_cfg(base_model_cfg, reg, entries, model_type='UniDet3D'):
    """Compose the per-dataset-list model config.

    Args:
        base_model_cfg: model dict from the joint config (deepcopied inside).
        reg: dataset_registry() output.
        entries: list of (name, class_list, overrides) in the desired order;
            overrides may replace canonical flags (e.g. the uniform eval
            geometry).
    """
    model = copy.deepcopy(base_model_cfg)
    model['type'] = model_type
    names, classes = [], []
    flags = dict(bbox_by_mask=[], target_by_distance=[], use_superpoints=[],
                 fast_nms=[])
    angles, iou_thr, topk, weights = [], [], [], []
    for name, class_list, overrides in entries:
        c = dict(reg[name])
        c.update(overrides or {})
        names.append(name)
        classes.append(list(class_list))
        for f in flags:
            flags[f].append(c[f])
        angles.append(c['angles'])
        iou_thr.append(c['iou_thr'])
        topk.append(c['topk'])
        weights.append(c['dataset_weight'])
    for f, v in flags.items():
        model[f] = v
    model['decoder']['datasets'] = names
    model['decoder']['datasets_classes'] = classes
    model['decoder']['angles'] = angles
    model['criterion']['datasets'] = names
    model['criterion']['topk'] = topk
    model['criterion']['datasets_weights'] = weights
    model['test_cfg']['iou_thr'] = iou_thr
    return model


def _insert_after(pipeline, type_names, new_transforms):
    """Insert new_transforms after the last transform whose type is in
    type_names."""
    idx = max(i for i, t in enumerate(pipeline) if t['type'] in type_names)
    return pipeline[:idx + 1] + new_transforms + pipeline[idx + 1:]


def _apply_data_fraction(entry, fraction):
    """Shrink a train entry for dry runs (partition scale or index cap)."""
    if fraction >= 1:
        return entry
    if 'partition' in entry:
        entry['partition'] = entry['partition'] * fraction
    else:
        import mmengine
        ann = mmengine.load(osp.join(REPO, entry['data_root'],
                                     entry['ann_file']))
        n = len(ann['data_list'] if isinstance(ann, dict) else ann)
        entry['indices'] = max(1, int(n * fraction))
    return entry


def stage_train_entries(reg, name, stage, label_visibility='all_current',
                        data_fraction=1.0):
    """Clone the dataset's train entries with `RemapToRevealedClasses`
    inserted right after the dataset's own label mapping, so ground-truth
    labels arrive as indices into sorted(C_stage)."""
    entries = []
    for src in reg[name]['train_entries']:
        entry = _apply_data_fraction(copy.deepcopy(src), data_fraction)
        pipeline = list(entry['pipeline'])
        remap = dict(type='RemapToRevealedClasses', dataset=name, stage=stage,
                     label_visibility=label_visibility)
        if any(t['type'].startswith('PointDetClassMapping')
               for t in pipeline):
            pipeline = _insert_after(
                pipeline,
                ('PointDetClassMappingScanNet', 'PointDetClassMappingS3DIS'),
                [remap])
        else:
            pipeline = _insert_after(pipeline, ('LoadAnnotations3D_',),
                                     [remap])
        entry['pipeline'] = pipeline
        entries.append(entry)
    return entries


def _finalize_train_cfg(cfg, seed, epochs, val_interval, save_best,
                        ckpt_interval=None, load_from=BACKBONE_CKPT):
    """Shared training tail (loop, LR schedule, checkpointing, runtime).

    `load_from=None` means the launcher sets it (surgered prev-stage ckpt).
    """
    cfg.train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=epochs,
                         val_interval=val_interval)
    cfg.param_scheduler = dict(type='PolyLR', begin=0, end=epochs, power=0.9)
    cfg.default_hooks.checkpoint = dict(
        type='CheckpointHook',
        interval=val_interval if ckpt_interval is None else ckpt_interval,
        max_keep_ckpts=3, save_last=True, save_best=save_best, rule='greater')
    cfg.custom_imports = dict(imports=['unidet3d', 'incremental'],
                              allow_failed_imports=False)
    cfg.randomness = dict(seed=seed)
    cfg.model_wrapper_cfg = dict(type='MMDistributedDataParallel',
                                 find_unused_parameters=True)
    cfg.load_from = load_from


def build_stage_train_cfg(stage, method, seed, epochs, val_interval,
                          label_visibility='all_current', manifest=None,
                          data_fraction=1.0, sched=None, cfg=None, reg=None,
                          model_type='UniDet3DIncremental'):
    """Full training config for (method, stage).

    `epochs` is the FULL horizon of this stage's PolyLR schedule (a shorter
    stage rescales the LR schedule via param_scheduler.end == epochs; it is
    never an early stop of a 256-epoch schedule). `sched` is the metadata
    label ('EOPT'/'256').

    The decoder gets one entry per dataset seen so far: earlier datasets keep
    their own canonical class lists, and the current dataset trains against
    the full revealed union sorted(C_k). The shared classification head is
    the sorted union of all entries plus no_obj (`unidet3d/encoder.py:151`),
    so it grows 19 -> 27 -> 29 -> 34 -> 34 -> 100 rows over Order 1. Classes
    revealed earlier that the current dataset does not annotate are therefore
    in the current softmax and receive only background-negative gradient.

    `model_type` is the registry name of the detector; a new method that
    subclasses `UniDet3DIncremental` passes its own name here.
    """
    m = manifest or get_manifest()
    if cfg is None:
        cfg = load_joint_cfg()
    if reg is None:
        reg = dataset_registry(cfg)
    name = m.dataset_at(stage)
    revealed = m.revealed(stage)
    own = list(reg[name]['classes'])

    model_entries = [(n, reg[n]['classes'], None)
                     for n in m.stage_order[:stage - 1]]
    model_entries.append((name, revealed, None))
    cfg.model = build_model_cfg(cfg.model, reg, model_entries,
                                model_type=model_type)

    cfg.train_dataloader.dataset.datasets = stage_train_entries(
        reg, name, stage, label_visibility, data_fraction)
    cfg.val_dataloader.dataset.datasets = [
        copy.deepcopy(reg[name]['val_entry'])]
    cfg.test_dataloader = cfg.val_dataloader

    # the per-stage val evaluator must score in the same space the model now
    # emits; it is monitoring only (save_best), never a reported number — the
    # scored readout is the separate pooled stage-6 evaluation.
    evaluator = dict(
        type='IndoorMetricIncremental',
        datasets=[name],
        datasets_classes=[revealed],
        datasets_canonical_classes=[own])
    cfg.val_evaluator = evaluator
    cfg.test_evaluator = evaluator

    _finalize_train_cfg(cfg, seed, epochs, val_interval,
                        save_best=f'{name}/mAP_0.50',
                        load_from=BACKBONE_CKPT if stage == 1 else None)
    cfg.stage_meta = dict(stage=stage, dataset=name, method=method,
                          num_revealed=len(revealed),
                          label_visibility=label_visibility, epochs=epochs,
                          sched=sched or ('256' if epochs == 256
                                          else f'{epochs}ep'))
    return cfg


def build_eval_cfg(stage, include_unseen=False, manifest=None,
                   task_id_mode='oracle', geometry='pipeline', pooled=False,
                   model_type='UniDet3D'):
    """Stage-aware evaluation config.

    task_id_mode:
      'oracle'  — per-dataset canonical vocabulary slice (the dataset of
                every scene is given), exactly the upstream joint-eval path.
                With include_unseen, datasets not yet trained are also scored
                on the classes already revealed (a forward-transfer reading).
      'unified' — one vocabulary sorted(C_k) applied to ALL seen datasets
                (no per-dataset vocabulary restriction; cross-dataset label
                confusion is possible and penalized). GT is remapped
                canonical -> sorted(C_k) by name in the metric.

    geometry='uniform' — one dataset-agnostic NMS/geometry setting
      everywhere (superpoint trimming off, fast_nms on, iou_thr 0.5);
      `angles` stays per dataset (it selects the box-head output format).

    pooled — unified plus a single pooled indoor_eval over all seen
      datasets' scenes (IndoorMetricPooled). This is the reported metric:
      stage 6, unified, uniform geometry, pooled.

    model_type — detector used for the unified readout. 'UniDet3D' (default)
      for every method whose test-time forward is the upstream one; a method
      with test-time components passes its own registered type.
    """
    assert task_id_mode in ('oracle', 'unified')
    assert not pooled or task_id_mode == 'unified', \
        "pooled scoring requires task_id_mode='unified'"
    m = manifest or get_manifest()
    cfg = load_joint_cfg()
    reg = dataset_registry(cfg)
    revealed = set(m.revealed(stage))
    seen = m.stage_order[:stage]
    if task_id_mode == 'unified':
        assert not include_unseen, 'unified covers seen datasets only'
        assert geometry in ('pipeline', 'uniform')
        target = list(m.revealed(stage))  # sorted(C_k)
        overrides = dict(use_superpoints=False, fast_nms=True,
                         iou_thr=0.5) if geometry == 'uniform' else None
        model_entries = [(n, target, overrides) for n in seen]
        cfg.model = build_model_cfg(cfg.model, reg, model_entries,
                                    model_type=model_type)
        cfg.test_dataloader = copy.deepcopy(cfg.val_dataloader)
        cfg.test_dataloader.dataset.datasets = [
            copy.deepcopy(reg[n]['val_entry']) for n in seen]
        cfg.val_dataloader = cfg.test_dataloader
        evaluator = dict(
            type='IndoorMetricPooled' if pooled else 'IndoorMetricIncremental',
            datasets=list(seen),
            datasets_classes=[list(target) for _ in seen],
            datasets_canonical_classes=[reg[n]['classes'] for n in seen])
        cfg.test_evaluator = evaluator
        cfg.val_evaluator = evaluator
        cfg.custom_imports = dict(imports=['unidet3d', 'incremental'],
                                  allow_failed_imports=False)
        return cfg
    unseen = m.stage_order[stage:] if include_unseen else []

    model_entries = [(n, reg[n]['classes'], None) for n in seen]
    eval_names, eval_targets, eval_canon = list(seen), \
        [reg[n]['classes'] for n in seen], [reg[n]['classes'] for n in seen]
    for n in unseen:
        restricted = [c for c in reg[n]['classes'] if c in revealed]
        if not restricted:
            continue
        model_entries.append((n, restricted, None))
        eval_names.append(n)
        eval_targets.append(restricted)
        eval_canon.append(reg[n]['classes'])

    # capped-topk predict for tiny restricted class slices; predictions are
    # identical whenever n_queries * n_classes >= topk_insts (seen datasets)
    cfg.model = build_model_cfg(
        cfg.model, reg, model_entries,
        model_type='UniDet3DIncremental' if include_unseen else 'UniDet3D')
    cfg.test_dataloader = copy.deepcopy(cfg.val_dataloader)
    cfg.test_dataloader.dataset.datasets = [
        copy.deepcopy(reg[n]['val_entry']) for n in eval_names]
    cfg.val_dataloader = cfg.test_dataloader
    if include_unseen:
        evaluator = dict(type='IndoorMetricIncremental',
                         datasets=eval_names,
                         datasets_classes=eval_targets,
                         datasets_canonical_classes=eval_canon)
    else:
        # bit-identical to the shipped upstream eval path
        evaluator = dict(type='IndoorMetric_', datasets=eval_names,
                         datasets_classes=eval_targets)
    cfg.test_evaluator = evaluator
    cfg.val_evaluator = evaluator
    cfg.custom_imports = dict(imports=['unidet3d', 'incremental'],
                              allow_failed_imports=False)
    return cfg


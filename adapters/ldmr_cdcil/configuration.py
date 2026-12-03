"""Local path adaptation around the pinned reference's actual builders.

Training pipelines, partitions, model, matcher and losses come from the
reference. In particular this does not import our historical fixed-head or
alternate matcher. The two-GPU layout is retained to match sampler padding.
"""
from copy import deepcopy
from pathlib import Path
import sys

from .contract import (REFERENCE, PROTOCOL_ID, ORDER, stage_spec)


def activate(upstream_root):
    upstream_root = Path(upstream_root).resolve()
    if not (upstream_root/'unidet3d/__init__.py').is_file():
        raise ValueError('upstream root must contain UniDet3D')
    for module in ('incremental', 'protocol'):
        if module in sys.modules:
            source = Path(sys.modules[module].__file__).resolve()
            if REFERENCE.resolve() not in source.parents:
                raise ValueError(f'{module} already loaded from a different source: {source}')
    sys.path.insert(0, str(upstream_root))
    sys.path.insert(0, str(REFERENCE.resolve()))


def localize(cfg, roots, workers):
    if set(roots) != set(ORDER) or type(workers) is not int or workers < 0:
        raise ValueError('six native roots and nonnegative worker count required')
    from incremental.config_builders import _entry_dataset_name
    for split in ('train', 'val', 'test'):
        loader = cfg[split+'_dataloader']
        loader.num_workers = workers
        loader.persistent_workers = workers > 0
        for entry in loader.dataset.datasets:
            name = _entry_dataset_name(entry, ORDER)
            root = Path(roots[name]).resolve()
            if name not in root.parts:
                raise ValueError('native routing requires dataset name in root path')
            entry.data_root = str(root)
    return cfg


def training_config(stage, roots, work_dir, backbone, previous=None, seed=0, workers=2):
    from incremental.config_builders import build_stage_train_cfg
    spec = stage_spec(stage)
    if (stage > 1) != bool(previous):
        raise ValueError('later stage needs its checked, expanded preceding checkpoint')
    cfg = build_stage_train_cfg(stage, 'finetune', seed, spec['epochs'], 32,
                               label_visibility='all_current', sched='EOPT')
    cfg = localize(cfg, roots, workers)
    if stage == 3:
        # The native mapper crashes after crops containing no S3DIS targets.
        # Preserve empty scenes; the safe wrapper delegates nonempty inputs.
        import ldmr_unidet3d.dataset_transforms
        cfg.custom_imports.imports.append('ldmr_unidet3d.dataset_transforms')
        for entry in cfg.train_dataloader.dataset.datasets:
            entry.filter_empty_gt = False
            for transform in entry.pipeline:
                if transform['type'] == 'PointDetClassMappingS3DIS':
                    transform['type'] = 'DatasetReplayS3DISMapping'
    cfg.train_dataloader.batch_size = 4  # exactly 2 GPUs x 4, like the reference
    cfg.val_dataloader.batch_size = cfg.test_dataloader.batch_size = 1
    cfg.work_dir = str(Path(work_dir).resolve())
    cfg.load_from = str(Path(previous if previous else backbone).resolve())
    cfg.resume = False
    cfg.launcher = 'pytorch'
    cfg.custom_imports.imports.append('ldmr_cdcil.hooks')
    cfg.setdefault('custom_hooks', []).append(dict(type='ReferenceCDCILCheckpointHook', stage=stage))
    cfg.cdcil = dict(protocol_id=PROTOCOL_ID, method='fine_tuning', **{
        k:v for k,v in spec.items() if k != 'protocol_id'})
    return cfg


def evaluation_config(stage, roots, work_dir, checkpoint, workers=2):
    from incremental.config_builders import build_eval_cfg
    cfg = build_eval_cfg(stage, task_id_mode='unified', geometry='uniform', pooled=True)
    cfg = localize(cfg, roots, workers)
    cfg.test_dataloader.batch_size = cfg.val_dataloader.batch_size = 1
    # One process with an initialized process group also satisfies native SyncBN.
    cfg.launcher = 'pytorch'
    cfg.work_dir = str(Path(work_dir).resolve())
    cfg.load_from = str(Path(checkpoint).resolve())
    cfg.resume = False
    return cfg

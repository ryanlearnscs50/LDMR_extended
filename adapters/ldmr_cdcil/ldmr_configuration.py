"""Compose native pseudo supervision, sealed replay and online LD for one stage."""
import json
from pathlib import Path
from .contract import stage_spec
from .configuration import training_config
from .contexts import replay_context
from .pseudo_configuration import attach_targets
from .ldmr_method import identity, exposure
from .preflight import sha256


def configure(cfg, roots, context, *, artifact_options=None, bank=None):
    from .bank import replay_seats
    from .ld_context import validate_context
    from .replay import replay_training_model_config
    from ldmr_unidet3d.sequence import verify_hashes
    stage = cfg.cdcil.stage
    if (stage > 1) != bool(bank):
        raise ValueError('later LDMR stages require a sealed preceding bank')
    seats = replay_seats(bank['path'], stage-1, bank['sha256']) if bank else []
    allocation = exposure(stage, len(seats))
    verify_hashes({context['path']: context['sha256']}, 'LDMR observation context')
    plan = json.loads(Path(context['path']).read_text())
    validate_context(plan, stage)
    for group in ('sources', 'inputs'):
        verify_hashes(plan[group], 'LDMR context '+group)
    observed = {s['lidar_path']: (s['dataset'], s['save_stage'])
                for s in plan['seats'] if s['save_stage'] < stage}
    expected = {s['lidar_path']: (s['context']['dataset'], s['context']['saved_stage']) for s in seats}
    if observed != expected:
        raise ValueError('LD observation seats differ from the sealed replay bank')
    cfg = attach_targets(cfg, artifact_options, teacher_method='ldmr')
    if stage > 1:
        templates = []
        for saved in sorted({s['context']['saved_stage'] for s in seats}):
            native = training_config(saved, roots, cfg.work_dir, cfg.load_from,
                previous=cfg.load_from if saved > 1 else None, workers=0)
            for entry in native.train_dataloader.dataset.datasets:
                entry = entry.to_dict()
                entry['cdcil_replay_context'] = replay_context(stage_spec(saved)['dataset'], saved, 'revealed')
                templates.append(entry)
        cfg.train_dataloader.dataset = dict(type='CDCILReplayDataset',
            current=cfg.train_dataloader.dataset, replay_templates=templates, seats=seats, stage=stage)
        cfg.train_dataloader.sampler = dict(type='CDCILExtraReplaySampler', stage=stage,
            current_size=stage_spec(stage)['samples_per_epoch'],
            replay_ids=[s['lidar_path'] for s in seats],
            replay_draws=allocation['replay_requested_draws'], seed=plan['seed'])
        model = replay_training_model_config(stage)
        # S3DIS needs the pseudo mask loss subclass even with replay slices.
        if stage == 3:
            model.update(type=cfg.model.type, cdcil_stage=stage)
        cfg.model = model
    cfg.custom_imports.imports.extend(['ldmr_cdcil.replay_dataset',
        'ldmr_cdcil.replay_sampling', 'ldmr_cdcil.ld_online', 'ldmr_cdcil.ldmr_hooks'])
    cfg.custom_hooks = [dict(type='LDMRCDCILCheckpointHook', stage=stage)
        if h['type'] == 'ReferenceCDCILCheckpointHook' else h for h in cfg.custom_hooks]
    cfg.custom_hooks.append(dict(type='AlignedLDReviewHook', context_path=context['path'],
                                context_sha256=context['sha256']))
    cfg.cdcil.pop('pending_method', None)
    cfg.cdcil.update(method='ldmr', method_id=identity(), bank=bank,
        extra_memory='native_saved_scene_replay_separate_batches', exposure=allocation,
        ld_context=dict(context))
    if sha256(context['path']) != context['sha256']:
        raise ValueError('LD context changed during configuration')
    return cfg

"""Build native LDMR replay experiments without replacing detector or Runner.

The same native data and continuous Runner path serves full official-data
training and explicitly limited diagnostics. Accuracy admission is separate.
"""
from copy import deepcopy
import json
from pathlib import Path

from .dataset_configuration import (dataset_stage_config, protocol_from_config,
    INDEXED_DATASETS, _box_pipeline)
from .dataset_protocol import native_dataset_from_path
from .sequence import verify_hashes


def dataset_ldmr_stage_config(base, stage, roots, work_dir, epochs, *,
                              context_path, context_sha256, replay_seats,
                              previous_checkpoint=None, pseudo_path=None,
                              batch_size=8, workers=2, validation_interval=1,
                              seed=200, allow_diagnostic=False):
    protocol = protocol_from_config(base)
    verify_hashes({str(context_path): context_sha256}, 'dataset LDMR measurement plan')
    context = json.loads(Path(context_path).read_text())
    if context['protocol_id'] != protocol.identity or context['stage'] != stage:
        raise ValueError('dataset LDMR context differs from requested stage')
    for key in ('inputs','sources'):
        verify_hashes(context[key], 'dataset LDMR planned '+key)
    diagnostic = context.get('diagnostic_scene_limit')
    if diagnostic is not None and not allow_diagnostic:
        raise ValueError('diagnostic dataset LDMR plan needs explicit acceptance')
    expected_replay = {(s['scene_id'],s['save_stage']) for s in context['seats'] if s['save_stage']<stage}
    requested = {(s['scene_id'],s['save_stage']) for s in replay_seats}
    if len(requested) != len(replay_seats) or requested != expected_replay:
        raise ValueError('dataset LDMR replay plan differs from sealed measurement seats')
    cfg = dataset_stage_config(base,stage,roots,work_dir,epochs,batch_size,workers,
        validation_interval,previous_checkpoint,method='pseudo',target_mode='boxes',
        pseudo_path=pseudo_path)
    templates = cfg['train_dataloader']['dataset']['datasets']
    replay_domains = {protocol.current_dataset(saved) for _,saved in requested}
    for original in base['train_dataloader']['dataset']['datasets']:
        domain = native_dataset_from_path(original['data_root'])
        if domain not in replay_domains:
            continue
        item = deepcopy(original)
        item['type'] = INDEXED_DATASETS[item['type']]
        item['data_root'] = str(Path(roots[domain]).absolute())
        item.pop('partition',None)
        # Replay retains native GT and saved-domain decoder projection. Current
        # pseudo labels must never be applied to an older domain's pipeline.
        item['pipeline'] = _box_pipeline(item['pipeline'], None)
        templates.append(item)
    cfg['train_dataloader']['dataset'] = dict(type='DatasetLDMRReplayDataset',
        datasets=templates,classes=protocol.classes,stage=stage,replay_seats=replay_seats,
        current_scene_ids=([s['scene_id'] for s in context['seats'] if s['save_stage']==stage]
                           if diagnostic is not None else None))
    cfg['train_dataloader']['sampler'] = dict(type='DatasetLDMRReviewSampler',seed=seed,shuffle=True)
    cfg['dataset_incremental'].update(method='ldmr',diagnostic_scene_limit=diagnostic,
        selection_policy='original_scannet_design2',reviewing_policy='original_ld_drop')
    cfg['custom_hooks'].append(dict(type='DatasetLDReviewHook',context_path=str(context_path),
        context_sha256=context_sha256,classes=protocol.classes,epochs=epochs,
        allow_diagnostic=allow_diagnostic))
    cfg['randomness'] = dict(seed=seed)
    return cfg

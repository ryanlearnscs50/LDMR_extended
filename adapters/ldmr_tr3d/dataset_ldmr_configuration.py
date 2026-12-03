"""Full-data original TR3D online LDMR dataset-stage configuration."""
from copy import deepcopy
import json
from pathlib import Path

from .configuration import dataset_stage_config
from ldmr_unidet3d.sequence import verify_hashes


def dataset_ldmr_config(base,protocol,exports,stage,work_dir,context_path,context_sha256,
                        replay_seats,epochs=12,batch_size=4,workers=2,repeats=15,
                        previous_checkpoint=None,pseudo_path=None,seed=200):
    verify_hashes({str(context_path):context_sha256},'TR3D LDMR measurement context')
    context = json.loads(Path(context_path).read_text())
    if (context['protocol_id'] != protocol.identity or context['stage'] != stage
            or context.get('diagnostic_scene_limit') is not None):
        raise ValueError('full TR3D LDMR requires a matching complete native context')
    for key in ('inputs','sources'):verify_hashes(context[key],'TR3D LDMR '+key)
    requested = {(s['scene_id'],s['save_stage']) for s in replay_seats}
    measured = {(s['scene_id'],s['save_stage']) for s in context['seats'] if s['save_stage']<stage}
    if requested != measured or len(requested) != len(replay_seats):
        raise ValueError('TR3D replay bank differs from the sealed measurement pool')
    cfg = dataset_stage_config(base,protocol,exports,stage,work_dir,epochs,batch_size,
        workers,repeats,previous_checkpoint,method='pseudo',pseudo_path=pseudo_path)
    cfg['custom_imports']['imports'].append('ldmr_tr3d.dataset_online')
    cfg['runner']['type'] = 'DatasetLDMRTR3DRunner'
    child = cfg['data']['train']['dataset']
    child.update(type='DatasetLDMRTR3DReplay',stage=stage,review_seed=seed,
        replay_seats=replay_seats,replay_ann_files=[exports[d]['train'] for d in protocol.seen_datasets(stage)[:-1]],
        filter_empty_gt=False)
    cfg['dataset_incremental'].update(method='ldmr',diagnostic_scene_limit=None,
        selection_policy='original_scannet_design2',reviewing_policy='original_ld_drop')
    cfg['checkpoint_config']['meta']['dataset_incremental_method'] = 'ldmr'
    # Store an ordinary serializable config, excluding the observer's own copy
    # to avoid recursion; the exact resolved config is additionally sealed.
    training = deepcopy(cfg)
    cfg['custom_hooks'].append(dict(type='DatasetLDMRTR3DHook',priority='LOWEST',
        context_path=str(context_path),context_sha256=context_sha256,
        training_config=training,seed=seed))
    return cfg

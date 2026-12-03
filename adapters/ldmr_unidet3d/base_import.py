"""Explicit, read-only class base reuse for FT/pseudo branches.

This is a shared historical initialization, not a claim that changed source
versions would independently train identical weights. Donor artifacts and both
source identities remain part of the branch evidence. No optimizer is resumed.
"""
from copy import deepcopy
import json
from pathlib import Path

from .sequence import (sha256, verify_hashes, verify_stage, stage_directory,
                       stage_files, stage_operations)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def compatible_arguments(old, new, protocol, last_stage):
    sun = protocol.stage_setting in ('sunrgbd40_s5_freqorder',
                                     'sunrgbd40_s3_20_10_10_freqorder')
    require(sun or protocol.stage_setting in ('scannet35_s5_freqorder',
            'scannet35_s3_freqorder_15_10_10'), 'unsupported shared-base protocol')
    require(last_stage > 1, 'base import needs incremental stages')
    require(new['memory_mode'] == 'none'
            and not new.get('reviewing') and new.get('ld_epochs') is None,
            'base import supports FT/pseudo branches without replay or LD only')
    if sun:
        from .stage_schedule import original_sun_passes
        schedule = original_sun_passes(protocol.stage_setting)
        require(old.get('recipe') == 'fine_tuning' and new.get('recipe') == 'pseudo'
                and old.get('memory_mode') == 'none' and not old.get('pseudo')
                and new.get('pseudo') is True and not old.get('reviewing')
                and old.get('ld_epochs') is None,
                'SUN base reuse requires a plain FT donor and named pseudo branch')
        require(old.get('stage_epochs') == new.get('stage_epochs') == schedule
                and old.get('epochs') == schedule[0] and last_stage == len(schedule),
                'SUN base reuse requires the complete original stage schedule')
    else:
        require(new.get('recipe', 'custom') == 'custom', 'unsupported branch recipe')
        require(old['memory_mode'] in ('none', 'scene') and old.get('recipe') in ('custom', 'ldmr'),
                'unsupported donor method')
    require(old.get('target_mode') == new.get('target_mode') == 'boxes',
            'base import requires box targets')
    for key in ('stage_setting', 'epochs', 'validation_interval', 'seed',
                'batch_size', 'workers', 'upstream_root', 'train_info', 'val_info'):
        require(key in old and key in new and str(old[key]) == str(new[key]),
                f'base import setting mismatch: {key}')


def compare_base_configs(recorded, candidate, old, directory, sampler_verified):
    """Allow only known stage-one bookkeeping differences; compare all other keys."""
    recorded, candidate = deepcopy(recorded), deepcopy(candidate)
    for config in (recorded, candidate):
        config['train_dataloader'].setdefault('drop_last', False)
    if old.get('reviewing'):
        require(sampler_verified, 'review sampler lacks exact epoch evidence')
        sampler = recorded['train_dataloader']['sampler']
        require(sampler == dict(type='LDMRReviewSampler', shuffle=True), 'unexpected review sampler')
        sampler['type'] = 'DefaultSampler'
    extra_hooks = []
    if old.get('ld_epochs') is not None:
        extra_hooks.append(dict(type='LDMRTrajectoryCheckpointHook', epochs=old['ld_epochs'],
                                stage=1, total_epochs=old['epochs']))
    if old.get('reviewing'):
        extra_hooks.append(dict(type='LDMROnlineReviewHook', stage=1,
            total_epochs=old['epochs'], upstream_root=old['upstream_root'],
            train_info=str(directory / 'train.pkl'), seed=old['seed'],
            stage_setting=old['stage_setting'], memory_mode=old['memory_mode'],
            object_source_info=None))
    require(recorded['custom_hooks'] == candidate['custom_hooks'] + extra_hooks,
            'base hook configuration mismatch')
    recorded['custom_hooks'] = candidate['custom_hooks']
    expected_imports = deepcopy(candidate['custom_imports'])
    if old.get('reviewing'):
        expected_imports['imports'].append('ldmr_unidet3d.reviewing_host')
    require(recorded['custom_imports'] == expected_imports, 'base custom imports mismatch')
    recorded['custom_imports'] = candidate['custom_imports']
    expected_protocol = deepcopy(candidate['ldmr_protocol'])
    expected_protocol['memory_mode'] = old['memory_mode']
    if old.get('ld_epochs') is not None:
        expected_protocol['ld_epochs'] = old['ld_epochs']
    if old.get('reviewing'):
        expected_protocol['reviewing'] = True
    require(recorded['ldmr_protocol'] == expected_protocol, 'base protocol metadata mismatch')
    recorded['ldmr_protocol'] = candidate['ldmr_protocol']
    differences = sorted(k for k in set(recorded) | set(candidate)
                         if recorded.get(k) != candidate.get(k))
    require(not differences, f'base resolved configuration mismatch: {differences}')


def prepare_base_import(previous_run, arguments, sources, inputs, protocol, last_stage):
    """Verify donor and return a stage-one inherited view plus sealed provenance.

    Caller computes current input hashes and supplies an unused destination.
    Framework imports are lazy: orchestration uses the isolated host runtime.
    """
    from mmengine.config import Config
    from mmengine.dataset import DefaultSampler
    import pickle
    import torch
    from .checkpoints import validate_checkpoint_state
    from .configuration import stage_config
    from .data import validate_stage_manifest, stage_records

    previous_run = Path(previous_run).absolute()
    old = json.loads((previous_run / 'arguments.json').read_text())
    status = json.loads((previous_run / 'status.json').read_text())
    compatible_arguments(old, arguments, protocol, last_stage)
    require(status.get('status') in ('complete', 'failed'), 'donor must be stopped')
    require(status.get('protocol_id') == protocol.identity and
            status.get('memory_mode') == old['memory_mode'], 'donor protocol/memory mismatch')
    require(not status.get('imported_base') and not status.get('inherited_stages'),
            'chained base imports are not supported')
    require(status.get('completed_stages', [])[:1] == [1], 'donor base is incomplete')
    operations = stage_operations(1, old['memory_mode'], old.get('pseudo', False))
    commands = status.get('commands', [])[:len(operations)]
    require([c.get('label') for c in commands] == ['s1_' + op for op in operations]
            and all(c.get('returncode') == 0 for c in commands), 'donor base commands failed or missing')
    old_sources = json.loads((previous_run / 'source_hashes.json').read_text())
    old_inputs = json.loads((previous_run / 'input_hashes.json').read_text())
    require(inputs and inputs == old_inputs, 'base input identities differ')
    verify_hashes(old_sources, 'donor source')
    verify_hashes(sources, 'branch source')
    verify_hashes(inputs, 'base inputs')
    verify_stage(previous_run, status, 1, old['epochs'], old['memory_mode'],
                 len(protocol.stages), old.get('pseudo', False), old.get('ld_epochs'), old.get('reviewing', False))
    directory = stage_directory(previous_run, 1, status)
    payloads = {}
    for split in ('train', 'val'):
        payloads[split] = validate_stage_manifest(directory / (split + '.pkl'),
            protocol, 1, old['memory_mode'], evaluation=split == 'val')
        full = pickle.loads(Path(arguments[split + '_info']).read_bytes())['data_list']
        expected = stage_records(full, protocol, 1, evaluation=split == 'val')
        # Converted records contain JSON values; ignore pickle memo/alias layout.
        require(json.dumps(payloads[split]['data_list'], sort_keys=True, allow_nan=False) == json.dumps(expected, sort_keys=True, allow_nan=False),
                f'base {split} records differ from current protocol preparation')
    sampler_verified = False
    if old.get('reviewing'):
        n = len(payloads['train']['data_list'])
        for epoch in range(1, old['epochs'] + 1):
            receipt = json.loads((directory / f'training/reviewing/epoch_{epoch}_sampling.json').read_text())
            sampler = DefaultSampler(list(range(n)), shuffle=True, seed=old['seed'])
            sampler.set_epoch(epoch - 1)
            require(receipt['review_k'] == 0 and receipt['indices'] == list(sampler)
                    and sorted(receipt['indices']) == list(range(n)), 'base sampling differs from default')
        sampler_verified = True
    config_path = directory / 'training/resolved_stage.py'
    recorded = Config.fromfile(str(config_path), import_custom_modules=False).to_dict()
    upstream = Path(arguments['upstream_root']) / 'configs/unidet3d_1xb8_scannet.py'
    candidate = stage_config(Config.fromfile(str(upstream), import_custom_modules=False).to_dict(),
        protocol, 1, train_info=directory / 'train.pkl', val_info=directory / 'val.pkl',
        work_dir=directory / 'training', memory_mode='none', epochs=arguments['epochs'],
        target_mode='boxes', validation_interval=arguments['validation_interval'])
    candidate['randomness'] = dict(seed=arguments['seed'])
    for split in ('train', 'val', 'test'):
        candidate[split + '_dataloader'].update(num_workers=arguments['workers'],
            persistent_workers=arguments['workers'] > 0,
            batch_size=arguments['batch_size'] if split == 'train' else 1)
    compare_base_configs(recorded, candidate, old, directory, sampler_verified)
    checkpoint = directory / 'training' / f'epoch_{old["epochs"]}.pth'
    saved = torch.load(checkpoint, map_location='cpu')
    validate_checkpoint_state(saved, saved['state_dict'], protocol, 1)
    require(saved['meta'].get('epoch') == old['epochs'] and saved['meta'].get('iter', 0) > 0,
            'base checkpoint lacks full training exposure')
    # Donor optimizer is retained as evidence only, never loaded by train_stage.
    def finite(value):
        import math
        if isinstance(value, torch.Tensor):
            require(bool(torch.isfinite(value).all()), 'nonfinite base optimizer')
        elif isinstance(value, dict):
            for child in value.values(): finite(child)
        elif isinstance(value, (tuple, list)):
            for child in value: finite(child)
        elif isinstance(value, float):
            require(math.isfinite(value), 'nonfinite base optimizer')
    require(bool(saved.get('optimizer', {}).get('state')), 'missing base optimizer evidence')
    finite(saved['optimizer'])
    manifests = {str(previous_run / (name + '.json')): sha256(previous_run / (name + '.json'))
                 for name in ('arguments', 'status', 'source_hashes', 'input_hashes')}
    donor_hashes = dict(manifests)
    donor_hashes.update(old_sources)
    donor_hashes.update(inputs)
    donor_hashes.update(status['artifact_hashes']['1'])
    provenance = dict(schema=1, donor_run=str(previous_run), donor_hashes=donor_hashes,
        checkpoint=str(checkpoint), checkpoint_sha256=sha256(checkpoint),
        donor_source_hashes=old_sources, branch_source_hashes=sources,
        protocol_id=protocol.identity, sampler_verified=sampler_verified,
        config_compatible=True, optimizer_reused=False,
        interpretation='Historical shared base; donor source is distinct from branch source. '
                       'No independent-training equivalence or final accuracy claim.')
    # Keep actual donor commands (including argv/logs), explicitly attributed.
    inherited_commands = [dict(deepcopy(c), inherited_from=str(previous_run)) for c in commands[:3]]
    base_files = stage_files(directory, 1, arguments['epochs'], 'none', len(protocol.stages))
    return dict(completed_stages=[1], commands=inherited_commands,
        inherited_stages={'1': str(directory)},
        artifact_hashes={'1': {str(p): status['artifact_hashes']['1'][str(p)] for p in base_files}},
        imported_base=provenance)


def verify_imported_base(status):
    """Recheck original provenance whenever auditing a completed branch."""
    provenance = status.get('imported_base')
    if provenance is None:
        return
    require(provenance.get('schema') == 1 and provenance.get('optimizer_reused') is False,
            'invalid imported base provenance')
    require(status.get('inherited_stages') == {'1': str(Path(provenance['checkpoint']).parent.parent)},
            'imported base stage path mismatch')
    verify_hashes(provenance['donor_hashes'], 'imported donor')
    verify_hashes(provenance['branch_source_hashes'], 'imported branch source')
    require(sha256(provenance['checkpoint']) == provenance['checkpoint_sha256'],
            'imported checkpoint changed')

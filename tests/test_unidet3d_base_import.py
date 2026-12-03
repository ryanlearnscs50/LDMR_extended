"""Shared bases must not silently cross protocols or training recipes."""
from copy import deepcopy
import json
from pathlib import Path
import sys

import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'adapters'))
from ldmr_unidet3d.protocol import ScanNet35Protocol
from ldmr_unidet3d.base_import import compatible_arguments, compare_base_configs, verify_imported_base
from ldmr_unidet3d.sequence import sha256


def settings():
    return dict(stage_setting='scannet35_s5_freqorder', memory_mode='none', recipe='custom',
        target_mode='boxes', epochs=180, validation_interval=15, seed=201,
        batch_size=8, workers=2, upstream_root='/upstream', train_info='/train', val_info='/val')


@pytest.mark.parametrize('key,value', [('stage_setting','scannet35_s3_15_10_10'),
    ('epochs',12), ('seed',200), ('batch_size',4), ('target_mode','masks'),
    ('train_info','/different'), ('val_info','/different'), ('workers',0),
    ('upstream_root','/changed'), ('validation_interval',1)])
def test_changed_recipe_rejected(key, value):
    old, new = settings(), settings()
    new[key] = value
    with pytest.raises(ValueError): compatible_arguments(old, new, ScanNet35Protocol(), 5)


@pytest.mark.parametrize('option', [{'memory_mode':'scene'}, {'reviewing':True},
    {'ld_epochs':[0,180]}, {'recipe':'ldmr'}])
def test_unsupported_branch_rejected(option):
    new=settings();new.update(option)
    with pytest.raises(ValueError):compatible_arguments(settings(),new,ScanNet35Protocol(),5)


def test_both_ft_and_pseudo_allowed():
    old=settings();old.update(memory_mode='scene',recipe='ldmr')
    for pseudo in (False,True):
        new=settings();new['pseudo']=pseudo
        compatible_arguments(old,new,ScanNet35Protocol(),5)


def configs():
    candidate=dict(train_dataloader=dict(sampler=dict(type='DefaultSampler',shuffle=True)),
        custom_hooks=[dict(type='LDMRProtocolCheckpointHook',stage=1)],
        custom_imports=dict(imports=['unidet3d','ldmr_unidet3d.host'],allow_failed_imports=False),
        ldmr_protocol=dict(memory_mode='none',reviewing=False),model=dict(depth=34),
        optim_wrapper=dict(lr=0.001),load_from=None)
    old=settings();old.update(memory_mode='scene',recipe='ldmr',reviewing=True,ld_epochs=[0,180])
    recorded=deepcopy(candidate)
    recorded['train_dataloader'].update(drop_last=False,sampler=dict(type='LDMRReviewSampler',shuffle=True))
    recorded['custom_imports']['imports'].append('ldmr_unidet3d.reviewing_host')
    recorded['ldmr_protocol'].update(memory_mode='scene',reviewing=True,ld_epochs=[0,180])
    recorded['custom_hooks'] += [dict(type='LDMRTrajectoryCheckpointHook',epochs=[0,180],stage=1,total_epochs=180),
        dict(type='LDMROnlineReviewHook',stage=1,total_epochs=180,upstream_root='/upstream',
             train_info='/base/train.pkl',seed=201,stage_setting=old['stage_setting'],
             memory_mode='scene',object_source_info=None)]
    return recorded,candidate,old


def test_bookkeeping_normalization_is_narrow_and_read_only():
    recorded,candidate,old=configs();before=deepcopy((recorded,candidate))
    compare_base_configs(recorded,candidate,old,Path('/base'),True)
    assert before==(recorded,candidate)


@pytest.mark.parametrize('damage',['model','optimizer','pretrain','hook','sampler','imports','protocol','unknown'])
def test_config_changes_cannot_hide_behind_normalization(damage):
    r,c,o=configs()
    if damage=='model': r['model']['depth']=101
    elif damage=='optimizer': r['optim_wrapper']['lr']=0.1
    elif damage=='pretrain':r['load_from']='/future_class_checkpoint'
    elif damage=='hook':r['custom_hooks'].append(dict(type='UnknownTrainingHook'))
    elif damage=='sampler':r['train_dataloader']['sampler']['shuffle']=False
    elif damage=='imports':r['custom_imports']['imports'].append('unknown')
    elif damage=='protocol':r['ldmr_protocol']['future_classes']=True
    else:r['unexpected_training_setting']=1
    with pytest.raises(ValueError):compare_base_configs(r,c,o,Path('/base'),True)


def test_sampler_evidence_required():
    r,c,o=configs()
    with pytest.raises(ValueError,match='sampler'):compare_base_configs(r,c,o,Path('/base'),False)


@pytest.mark.parametrize('damage',['checkpoint','donor_source','branch_source','path','optimizer'])
def test_provenance_rechecked_after_branch(damage,tmp_path):
    checkpoint=tmp_path/'stage_1/training/epoch_180.pth';checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b'original')
    donor=tmp_path/'donor.py';donor.write_bytes(b'donor')
    branch=tmp_path/'branch.py';branch.write_bytes(b'branch')
    state=dict(inherited_stages={'1':str(checkpoint.parent.parent)}, imported_base=dict(
        schema=1,optimizer_reused=False,checkpoint=str(checkpoint),checkpoint_sha256=sha256(checkpoint),
        donor_hashes={str(checkpoint):sha256(checkpoint),str(donor):sha256(donor)},
        branch_source_hashes={str(branch):sha256(branch)}))
    verify_imported_base(state)
    if damage=='checkpoint':checkpoint.write_bytes(b'changed')
    elif damage=='donor_source':donor.write_bytes(b'changed')
    elif damage=='branch_source':branch.write_bytes(b'changed')
    elif damage=='path':state['inherited_stages']['1']='/wrong'
    else:state['imported_base']['optimizer_reused']=True
    with pytest.raises(ValueError):verify_imported_base(state)


def test_s3_uses_its_own_base_protocol():
    old=settings();old['stage_setting']='scannet35_s3_freqorder_15_10_10'
    compatible_arguments(old,dict(old),ScanNet35Protocol(old['stage_setting']),3)


@pytest.mark.parametrize('setting', ['sunrgbd40_s5_freqorder', 'sunrgbd40_s3_20_10_10_freqorder'])
def test_sun_plain_ft_base_can_supply_matched_pseudo(setting):
    from ldmr_unidet3d.protocol import class_protocol
    from ldmr_unidet3d.stage_schedule import original_sun_passes
    protocol=class_protocol(setting)
    old=settings();old.update(stage_setting=setting,recipe='fine_tuning',pseudo=False,
        stage_epochs=original_sun_passes(setting),epochs=75)
    new=dict(old,recipe='pseudo',pseudo=True)
    compatible_arguments(old,new,protocol,len(protocol.stages))
    for damaged in (dict(new,stage_epochs=[75]*len(protocol.stages)),
                    dict(new,recipe='ldmr',memory_mode='scene'),dict(new,seed=200)):
        with pytest.raises(ValueError):compatible_arguments(old,damaged,protocol,len(protocol.stages))
    with pytest.raises(ValueError):compatible_arguments(dict(old,pseudo=True),new,protocol,len(protocol.stages))

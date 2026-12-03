"""Domain increments must not silently become disjoint class increments."""
import sys
from pathlib import Path
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'adapters'))
from ldmr_unidet3d.dataset_protocol import DatasetIncrementalProtocol, DATASET_ORDER, native_dataset_from_path
from ldmr_unidet3d.dataset_configuration import dataset_stage_config

def fixture():
    classes={d:['chair',d+'_only'] for d in DATASET_ORDER}
    classes['s3dis']=['chair','bookcase']
    return DatasetIncrementalProtocol(classes)

def test_overlapping_classes_and_pseudo_supervision():
    p=fixture()
    assert p.current_dataset(2)=='arkitscenes'
    assert set(p.seen_classes(2))=={'chair','scannet_only','arkitscenes_only'}
    assert tuple(p.global_classes[i] for i in p.pseudo_classes(2))==('scannet_only',)
    assert p.pseudo_classes(1)==()
    assert p.scene_key('scannet','0001')!=p.scene_key('3rscan','0001')
    assert len(p.seen_datasets(6))==6

@pytest.mark.parametrize('bad',[0,7,True,1.0,'1'])
def test_strict_stage(bad):
    with pytest.raises(ValueError): fixture().seen_datasets(bad)

def test_stable_exact_names_and_routing():
    p=fixture()
    assert DatasetIncrementalProtocol(dict(reversed(list(p.classes.items())))).identity==p.identity
    assert native_dataset_from_path('/mnt/scannet/points/a.bin')=='scannet'
    for bad in ('/mnt/scannet35/a.bin','/mnt/scannet/3rscan/a.bin'):
        with pytest.raises(ValueError): native_dataset_from_path(bad)

def base_config():
    p=fixture()
    native=('scannet','s3dis','multiscan','3rscan','scannetpp','arkitscenes')
    datasets=[dict(type=d, data_root='data/'+d, ann_file=d+'.pkl',partition=.1) for d in native]
    # S3DIS uses multiple train-area annotation files.
    datasets += [dict(type='s3dis',data_root='data/s3dis',ann_file='area2.pkl')]
    return dict(model=dict(type='UniDet3D',decoder=dict(datasets=list(native),datasets_classes=[list(p.classes[d]) for d in native]),criterion=dict(matcher=dict(type='UniMatcher'))), train_dataloader=dict(dataset=dict(datasets=datasets)),val_dataloader=dict(dataset=dict(datasets=datasets)),custom_hooks=[])

def test_stage_filters_dataset_not_class_and_retains_native_geometry_slots():
    base=base_config()
    roots={d:'/prepared/'+d for d in DATASET_ORDER}
    for stage,current in enumerate(DATASET_ORDER,1):
        cfg=dataset_stage_config(base,stage,roots,'/work',30,previous_checkpoint='/prior.pth' if stage>1 else None)
        train=cfg['train_dataloader']['dataset']['datasets']
        val=cfg['val_dataloader']['dataset']['datasets']
        assert {x['type'] for x in train}=={current}
        assert {x['type'] for x in val}==set(DATASET_ORDER[:stage])
        assert all('partition' not in x for x in train)
        assert cfg['model']['decoder']==base['model']['decoder']
        assert cfg['val_evaluator']['datasets']==list(DATASET_ORDER[:stage])
        if stage==3: assert len(train)==2
    assert 'partition' in base['train_dataloader']['dataset']['datasets'][0]

@pytest.mark.parametrize('stage,previous',[(1,'prior.pth'),(2,None)])
def test_reject_missing_or_extra_previous_checkpoint(stage,previous):
    with pytest.raises(ValueError): dataset_stage_config(base_config(),stage,{d:'/data/'+d for d in DATASET_ORDER},'/work',30,previous_checkpoint=previous)

def test_joint_exposes_all_domains_from_fresh_initialization():
    base=base_config();roots={d:'/prepared/'+d for d in DATASET_ORDER}
    cfg=dataset_stage_config(base,6,roots,'/joint',180,method='joint',validation_interval=15)
    assert {x['type'] for x in cfg['train_dataloader']['dataset']['datasets']}==set(DATASET_ORDER)
    assert len(cfg['train_dataloader']['dataset']['datasets'])==7
    assert cfg['load_from'] is None and cfg['custom_hooks'][-1]['joint'] is True
    assert cfg['dataset_incremental']['current_dataset'] is None
    for stage,previous in [(1,None),(6,'pretrained.pth')]:
        with pytest.raises(ValueError):dataset_stage_config(base,stage,roots,'/joint',180,method='joint',previous_checkpoint=previous)

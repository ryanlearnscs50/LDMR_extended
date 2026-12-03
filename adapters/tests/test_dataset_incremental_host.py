"""Native six-domain construction and exact stage transfer safeguards."""
import os
from pathlib import Path
import pytest
import torch
from mmengine.config import Config
from mmengine.registry import init_default_scope
from mmdet3d.registry import MODELS
from ldmr_unidet3d.dataset_configuration import dataset_stage_config, protocol_from_config
from ldmr_unidet3d.dataset_host import validate_dataset_checkpoint, DatasetIncrementalCheckpointHook
from ldmr_unidet3d.dataset_protocol import DATASET_ORDER


def test_native_six_dataset_model_and_runtime_stage_transfer(tmp_path):
    upstream=Path(os.environ['UNIDET3D_ROOT'])
    base=Config.fromfile(str(upstream/'configs/unidet3d_1xb8_scannet_s3dis_multiscan_3rscan_scannetpp_arkitscenes.py')).to_dict()
    roots={d:str(tmp_path/d) for d in DATASET_ORDER}
    cfg=dataset_stage_config(base,2,roots,tmp_path/'run',30,previous_checkpoint=tmp_path/'prior.pth')
    init_default_scope('mmdet3d')
    model=MODELS.build(cfg['model'])
    from mmdet3d.structures import DepthInstance3DBoxes
    empty=DepthInstance3DBoxes(torch.empty((0,6)),box_dim=6,with_yaw=False)
    support=model.get_targets(torch.randn(10,3),empty,6)
    assert support.shape==(0,10) and support.dtype==torch.bool
    protocol=protocol_from_config(base)
    assert model.decoder.outs_cls[2].out_features==len(protocol.global_classes)+1
    for name in DATASET_ORDER:
        assert model.get_dataset(str(tmp_path/name/'points/a.bin'))==name
        index=model.decoder.datasets.index(name)
        projected=model.decoder.datasets_cls_idxs[index]
        assert len(projected)==len(protocol.classes[name])+1
        assert tuple(projected[:-1])==protocol.local_to_global[name]
    state=model.state_dict()
    checkpoint=dict(meta=dict(dataset_incremental_protocol_id=protocol.identity,dataset_incremental_stage=1),state_dict=state)
    validate_dataset_checkpoint(checkpoint,state,protocol.identity,1)
    path=tmp_path/'prior.pth'
    torch.save(checkpoint,path)
    class Runner:
        work_dir=str(tmp_path)
    runner=Runner();runner.model=model
    hook=DatasetIncrementalCheckpointHook(protocol.identity,2,str(path))
    hook.before_train(runner)
    assert (tmp_path/'loaded_initialization.json').is_file()
    with torch.no_grad(): model.decoder.outs_cls[2].bias.add_(1)
    with pytest.raises(ValueError,match='not loaded exactly'): hook.before_train(runner)
    with pytest.raises(ValueError,match='stage mismatch'): validate_dataset_checkpoint(checkpoint,model.state_dict(),protocol.identity,2)


def test_native_decoder_train_eval_projection_and_pseudo_gradient():
    from ldmr_unidet3d.dataset_host import DatasetIncrementalEncoder
    from unidet3d.encoder import UniDet3DEncoder
    from unidet3d.criterion import UniDet3DCriterion
    from unidet3d.structures import InstanceData_
    from mmdet3d.structures import DepthInstance3DBoxes
    options=dict(num_layers=1,datasets_classes=[['chair','cabinet'],['chair','table']],in_channels=4,d_model=8,num_heads=2,hidden_dim=16,dropout=0.,activation_fn='gelu',datasets=['scannet','s3dis'],angles=[False,False])
    original=UniDet3DEncoder(**options)
    decoder=DatasetIncrementalEncoder(training_datasets_classes=[['chair','cabinet'],['chair','table','cabinet']],**options)
    decoder.load_state_dict(original.state_dict(),strict=True)
    features=[torch.randn(10,4)]
    centers=[torch.randn(10,3)]
    original.eval();decoder.eval()
    expected=original(features,centers,['s3dis'])
    actual=decoder(features,centers,['s3dis'])
    assert torch.equal(actual['cls_preds'][0],expected['cls_preds'][0])
    assert torch.equal(actual['bboxes'][0],expected['bboxes'][0])
    decoder.train()
    outputs=decoder(features,centers,['s3dis'])
    assert outputs['cls_preds'][0].shape==(10,4)
    assert actual['cls_preds'][0].shape==(10,3)
    inst=InstanceData_(labels_3d=torch.tensor([2]),bboxes_3d=DepthInstance3DBoxes(torch.tensor([[0.,0,0,1,1,1]]),box_dim=6,with_yaw=False,origin=(.5,.5,.5)),query_masks=torch.ones((1,10),dtype=torch.bool))
    init_default_scope('mmdet3d')
    criterion=UniDet3DCriterion(matcher=dict(type='LDMRUniMatcher',costs=[dict(type='QueryClassificationCost',weight=.5),dict(type='BboxCostJointTraining',weight=2.,loss_simple=dict(type='UniDet3DAxisAlignedIoULoss',mode='diou',reduction='none'),loss_rotated=dict(type='UniDet3DRotatedIoU3DLoss',mode='diou',reduction='none'))]),loss_weight=[.5,1.],non_object_weight=.1,iter_matcher=True,bbox_loss_simple=dict(type='UniDet3DAxisAlignedIoULoss',mode='diou',reduction='none'),bbox_loss_rotated=dict(type='UniDet3DRotatedIoU3DLoss',mode='diou',reduction='none'),datasets=['scannet','s3dis'],datasets_weights=[1,1],topk=[6,3])
    loss=criterion(outputs,[inst],['s3dis'])['det_loss']
    assert torch.isfinite(loss)
    loss.backward()
    # Alphabetical global row zero is cabinet, an old-only S3DIS target here.
    gradient=decoder.outs_cls[2].weight.grad[0]
    assert torch.isfinite(gradient).all() and gradient.abs().sum()>0


def test_incremental_native_loader_honors_requested_scene_index():
    from ldmr_unidet3d.dataset_host import Incremental3RScan
    dataset=Incremental3RScan.__new__(Incremental3RScan)
    dataset._fully_initialized=True
    dataset.test_mode=False
    dataset.max_refetch=0
    dataset.prepare_data=lambda index: dict(index=index)
    assert [dataset[i]['index'] for i in range(5)]==list(range(5))


def test_teacher_geometry_excludes_all_annotation_targets():
    import runpy
    path=Path(__file__).resolve().parents[1]/'tools/generate_dataset_pseudo.py'
    helpers=runpy.run_path(str(path))
    info=dict(lidar_points=dict(lidar_path='/data/scannet/points/a.bin'),lidar_path='/data/scannet/points/a.bin',super_pts_path='/data/scannet/super/a.bin',axis_align_matrix=[[1]],instances=['hidden'],ann_info=dict(gt_labels_3d=[9]),pts_semantic_mask_path='/hidden/semantic.bin',pts_instance_mask_path='/hidden/instance.bin')
    record=helpers['geometry_record'](info)
    assert set(record)=={'lidar_points','lidar_path','super_pts_path','axis_align_matrix'}
    pipeline=helpers['inference_pipeline']([dict(type='LoadAnnotations3D_',with_mask_3d=True,with_seg_3d=True,with_bbox_3d=True,with_label_3d=True),dict(type='Pack3DDetInputs_',keys=['gt_labels_3d'])])
    assert all(pipeline[0][k] is False for k in ('with_mask_3d','with_seg_3d','with_bbox_3d','with_label_3d'))
    assert pipeline[-1]['keys']==['points','sp_pts_mask']


def test_teacher_point_manifest_uses_no_image_prefix(tmp_path):
    import pickle
    import runpy
    helpers=runpy.run_path(str(Path(__file__).resolve().parents[1]/'tools/generate_dataset_pseudo.py'))
    record=helpers['geometry_record'](dict(
        lidar_points=dict(lidar_path='/data/arkitscenes/offline_prepared_data/a.bin'),
        lidar_path='/data/arkitscenes/offline_prepared_data/a.bin',
        super_pts_path='/data/arkitscenes/super_points/a.bin'))
    manifest=tmp_path/'geometry.pkl'
    with manifest.open('wb') as stream:
        pickle.dump(dict(metainfo={},data_list=[record]),stream)
    dataset=helpers['geometry_dataset'](manifest, [])
    assert len(dataset)==1
    loaded=dataset[0]
    assert loaded['lidar_path']==record['lidar_path']
    assert loaded['super_pts_path']==record['super_pts_path']
    assert 'img_path' not in loaded and 'ann_info' not in loaded


def test_dataset_ld_initialization_requires_actual_loaded_epoch_zero(tmp_path):
    from ldmr_unidet3d.dataset_host import DatasetLDInitializationHook
    model=torch.nn.Linear(2,2)
    path=tmp_path/'previous.pth'
    torch.save(dict(meta=dict(dataset_incremental_protocol_id='fixture',
        dataset_incremental_stage=1),state_dict=model.state_dict()),path)
    class Runner:
        epoch=0
        iter=0
        work_dir=str(tmp_path)
        calls=[]
        def save_checkpoint(self,*args,**kwargs):
            self.calls.append((args,kwargs))
    runner=Runner();runner.model=model
    hook=DatasetLDInitializationHook('fixture',2,str(path))
    hook.before_train(runner)
    options=runner.calls[0][1]
    assert options['meta']['epoch']==0
    assert options['meta']['dataset_initialized_from_stage']==1
    assert options['save_optimizer'] is False
    assert options['filename']=='initialization.pth'
    with torch.no_grad():model.bias.add_(1)
    with pytest.raises(ValueError,match='not loaded exactly'):hook.before_train(runner)
    runner.iter=1
    with pytest.raises(ValueError,match='precede optimizer'):hook.before_train(runner)


def test_rotated_pseudo_targets_keep_native_yaw_and_local_training_label():
    import numpy as np
    from ldmr_unidet3d.dataset_protocol import DatasetIncrementalProtocol,DATASET_ORDER
    from ldmr_unidet3d.dataset_pseudo import dataset_pseudo_policy,training_classes
    from ldmr_unidet3d.dataset_transforms import DatasetMergePseudoBoxes
    from mmdet3d.structures import DepthInstance3DBoxes
    protocol=DatasetIncrementalProtocol({d:['chair',d] for d in DATASET_ORDER})
    obj=DatasetMergePseudoBoxes.__new__(DatasetMergePseudoBoxes)
    obj.protocol=protocol;obj.stage=2
    label=protocol.pseudo_classes(2)[0]
    key='/fixture/arkitscenes/points/a.bin'
    obj.payload=dict(policy=dataset_pseudo_policy(2),predictions={key:dict(boxes=[[5.,2,3,1,2,3,.7]],labels=[label],scores=[.99])})
    obj.labels=training_classes(protocol,2,'arkitscenes')
    obj.global_to_training={protocol.global_classes.index(n):i for i,n in enumerate(obj.labels)}
    sample=dict(lidar_path=key,gt_bboxes_3d=DepthInstance3DBoxes(torch.tensor([[0.,0,0,1,1,1,.3]]),box_dim=7,with_yaw=True,origin=(.5,.5,.5)),gt_labels_3d=np.array([0]))
    result=obj.transform(sample)
    assert result['dataset_pseudo_count']==1 and result['gt_labels_3d'].tolist()==[0,2]
    assert torch.allclose(result['gt_bboxes_3d'].gravity_center[1],torch.tensor([5.,2,3]))
    assert abs(float(result['gt_bboxes_3d'].tensor[1,6])-.7)<1e-6
    with pytest.raises(ValueError,match='merged twice'):obj.transform(result)

"""TR3D native geometry and per-domain evaluation over a fixed global head."""
import pickle
import sys
from pathlib import Path
import numpy as np
import pytest
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'adapters'),str(ROOT/'configs/_base_/class_mappings')]
from ldmr_unidet3d.dataset_protocol import DatasetIncrementalProtocol, DATASET_ORDER
from ldmr_tr3d.dataset import DatasetIncremental3DDataset
from ldmr_tr3d.configuration import dataset_stage_config
from mmdet3d.core.bbox import DepthInstance3DBoxes


def test_exported_labels_box_origin_and_native_evaluation(tmp_path,monkeypatch):
    p=DatasetIncrementalProtocol({d:['chair',d] for d in DATASET_ORDER})
    paths=[]
    for domain in ('scannet','3rscan'):
        global_label=p.local_to_global[domain][1]
        record=dict(sample_idx=domain,point_cloud=dict(lidar_idx=domain),lidar_points=dict(lidar_path=str(tmp_path/(domain+'.bin'))),dataset=domain,annos=dict(gt_num=1,gt_boxes_upright_depth=np.array([[1,2,3,2,2,2]],dtype=np.float32),**{'class':np.array([global_label])},native_class=np.array([1]),axis_align_matrix=np.eye(4,dtype=np.float32)))
        payload=dict(format_version=1,protocol_id=p.identity,global_classes=p.global_classes,dataset_classes=p.classes,records=[record])
        path=tmp_path/(domain+'.pkl');path.write_bytes(pickle.dumps(payload));paths.append(str(path))
    dataset=DatasetIncremental3DDataset(paths,[],classes=p.global_classes,test_mode=True)
    ann=dataset.get_ann_info(0)
    np.testing.assert_allclose(ann['gt_bboxes_3d'].gravity_center.numpy(),[[1,2,3]])
    assert ann['gt_bboxes_3d'].with_yaw
    assert 'axis_align_matrix' in dataset.get_data_info(0)['ann_info']
    calls=[]
    def evaluate(gt,predictions,thresholds,categories,**kwargs):
        calls.append((gt,predictions,categories))
        assert list(categories.values())[0]=='chair' and len(categories)==2
        assert gt[0]['class'].tolist()==[1]
        assert predictions[0]['labels_3d'].tolist()==[1]
        return {'mAP_0.25':float('nan'),'mAP_0.50':float('nan'),
                categories[0]+'_AP_0.25':float('nan'),categories[1]+'_AP_0.25':.5,
                categories[0]+'_AP_0.50':float('nan'),categories[1]+'_AP_0.50':.25}
    monkeypatch.setattr('ldmr_tr3d.dataset.indoor_eval',evaluate)
    results=[]
    for domain in ('scannet','3rscan'):
        good=p.local_to_global[domain][1]
        bad=next(i for i in range(len(p.global_classes)) if i not in p.local_to_global[domain])
        results.append(dict(boxes_3d=DepthInstance3DBoxes(torch.tensor([[1.,2,3,2,2,2],[0.,0,0,1,1,1]]),box_dim=6,with_yaw=False,origin=(.5,.5,.5)),labels_3d=torch.tensor([good,bad]),scores_3d=torch.tensor([.9,.8])))
    metrics=dataset.evaluate(results)
    assert len(calls)==2 and metrics['scannet/mAP_0.25']==.5 and metrics['3rscan/mAP_0.50']==.25


def test_tr3d_retains_reference_detector_optimizer_and_native_stage_data():
    from mmcv import Config
    base=Config.fromfile(str(ROOT/'configs/tr3d/tr3d_sunrgbd-3d-40class.py')).to_dict()
    p=DatasetIncrementalProtocol({d:['chair',d] for d in DATASET_ORDER})
    exports={d:dict(train=d+'_train.pkl',val=d+'_val.pkl') for d in DATASET_ORDER}
    cfg=dataset_stage_config(base,p,exports,2,'/new',previous_checkpoint='/previous.pth')
    assert cfg['model']['type']==base['model']['type']
    assert cfg['model']['backbone']==base['model']['backbone']
    assert cfg['model']['neck']==base['model']['neck']
    assert cfg['model']['head']['n_reg_outs']==8
    assert cfg['optimizer']==base['optimizer']
    assert cfg['lr_config']['step']==[8,11]
    assert cfg['data']['train']['dataset']['ann_files']==['arkitscenes_train.pkl']
    assert cfg['data']['val']['ann_files']==['scannet_val.pkl','arkitscenes_val.pkl']


def pseudo_fixture(tmp_path):
    import json
    from ldmr_unidet3d.dataset_pseudo import dataset_pseudo_policy
    from ldmr_unidet3d.sequence import sha256
    p=DatasetIncrementalProtocol({d:['chair',d] for d in DATASET_ORDER})
    point=tmp_path/'arkitscenes'/'points'/'a.bin';point.parent.mkdir(parents=True)
    np.ones((4,6),dtype=np.float32).tofile(point)
    label=p.global_classes.index('chair');old=p.global_classes.index('scannet')
    row=dict(sample_idx=p.scene_key('arkitscenes','a.bin'),point_cloud=dict(lidar_idx='a'),
        lidar_points=dict(lidar_path=str(point)),dataset='arkitscenes',annos=dict(gt_num=1,
        gt_boxes_upright_depth=np.array([[0.,0,0,1,1,1]],dtype=np.float32),
        **{'class':np.array([label])},native_class=np.array([0]),axis_align_matrix=np.eye(4,dtype=np.float32)))
    export=tmp_path/'native.pkl';export.write_bytes(pickle.dumps(dict(format_version=1,protocol_id=p.identity,
        global_classes=p.global_classes,dataset_classes=p.classes,records=[row])))
    teacher=tmp_path/'teacher.pth';teacher.write_bytes(b'fixture checkpoint identity, not trained weights')
    config=tmp_path/'teacher.py';config.write_text('# fixture source')
    value=dict(version=1,protocol_id=p.identity,stage=2,teacher_stage=1,teacher_backbone='TR3D',
        teacher_input_fields=['points'],teacher_sha256=sha256(teacher),teacher_config_sha256=sha256(config),
        global_classes=list(p.global_classes),eligible_global_ids=list(p.pseudo_classes(2)),
        coordinates='native_depth_gravity',policy=dataset_pseudo_policy(2),annotations={str(export):sha256(export)},
        geometry={str(point):sha256(point)},superpoints={},sources={str(config):sha256(config)},
        predictions={str(point):dict(boxes=[[5.,2,3,1,2,3,.7]],labels=[old],scores=[.99])})
    artifact=tmp_path/'pseudo.json';artifact.write_text(json.dumps(value))
    return p,row,export,teacher,artifact,value


def test_tr3d_pseudo_targets_keep_yaw_and_do_not_mutate_native_gt(tmp_path):
    p,row,export,teacher,artifact,value=pseudo_fixture(tmp_path)
    from ldmr_unidet3d.sequence import sha256
    dataset=DatasetIncremental3DDataset([str(export)],[],classes=p.global_classes,
        pseudo_path=artifact,pseudo_stage=2,teacher_sha256=sha256(teacher),pseudo_sha256=sha256(artifact))
    ann=dataset.get_ann_info(0)
    assert ann['dataset_pseudo_count']==1
    assert ann['gt_labels_3d'].tolist()==[p.global_classes.index('chair'),p.global_classes.index('scannet')]
    np.testing.assert_allclose(ann['gt_bboxes_3d'].gravity_center.numpy(),[[0,0,0],[5,2,3]])
    assert float(ann['gt_bboxes_3d'].tensor[1,6])==pytest.approx(.7)
    assert dataset.data_infos[0]['annos']['gt_num']==1
    assert len(dataset.get_ann_info(0)['gt_labels_3d'])==2
    with pytest.raises(ValueError,match='evaluation/inference'):
        DatasetIncremental3DDataset([str(export)],[],classes=p.global_classes,test_mode=True,
            pseudo_path=artifact,pseudo_stage=2,teacher_sha256=sha256(teacher))


def test_tr3d_pseudo_configuration_preserves_validation_and_original_optimizer(tmp_path):
    from mmcv import Config
    from ldmr_tr3d.dataset_pseudo import teacher_dataset_config
    p,row,export,teacher,artifact,value=pseudo_fixture(tmp_path)
    base=Config.fromfile(str(ROOT/'configs/tr3d/tr3d_sunrgbd-3d-40class.py')).to_dict()
    exports={d:dict(train=str(export),val=str(export)) for d in DATASET_ORDER}
    cfg=dataset_stage_config(base,p,exports,2,tmp_path/'train',previous_checkpoint=teacher,
        method='pseudo',pseudo_path=artifact)
    assert cfg['dataset_incremental']['method']=='pseudo'
    assert cfg['data']['train']['dataset']['pseudo_stage']==2
    assert 'pseudo_path' not in cfg['data']['val'] and 'pseudo_path' not in cfg['data']['test']
    assert cfg['optimizer']==base['optimizer']
    previous=dataset_stage_config(base,p,exports,1,tmp_path/'previous')
    inference=teacher_dataset_config(previous,exports,p,2,2)
    assert inference['ann_files']==[str(export)] and inference['test_mode']
    assert inference['filter_empty_gt'] is False
    bad=__import__('copy').deepcopy(previous)
    bad['data']['test']['pipeline'].append(dict(type='LoadAnnotations3D'))
    with pytest.raises(ValueError,match='annotation-free'):teacher_dataset_config(bad,exports,p,2)


def test_tr3d_artifact_rejects_other_backbone_hidden_labels_and_target_inputs(tmp_path):
    import json
    from ldmr_unidet3d.sequence import sha256
    from ldmr_unidet3d.dataset_pseudo import load_dataset_pseudo
    p,row,export,teacher,artifact,value=pseudo_fixture(tmp_path)
    with pytest.raises(ValueError,match='backbone mismatch'):
        load_dataset_pseudo(artifact,p,2,sha256(teacher))
    altered=__import__('copy').deepcopy(value)
    altered['teacher_input_fields']=['points','gt_labels_3d'];artifact.write_text(json.dumps(altered))
    with pytest.raises(ValueError,match='points only'):
        load_dataset_pseudo(artifact,p,2,sha256(teacher),teacher_backbone='TR3D')
    altered=__import__('copy').deepcopy(value)
    altered['predictions'][row['lidar_points']['lidar_path']]['labels']=[p.global_classes.index('chair')]
    artifact.write_text(json.dumps(altered))
    with pytest.raises(ValueError,match='old-only'):
        load_dataset_pseudo(artifact,p,2,sha256(teacher),teacher_backbone='TR3D')


def test_resolved_legacy_config_roundtrip_without_yapf(tmp_path):
    from mmcv import Config
    from ldmr_tr3d.config_io import write_resolved_config
    base=Config.fromfile(str(ROOT/'configs/tr3d/tr3d_sunrgbd-3d-40class.py')).to_dict()
    p=DatasetIncrementalProtocol({d:['chair',d] for d in DATASET_ORDER})
    exports={d:dict(train=d+'_train.pkl',val=d+'_val.pkl') for d in DATASET_ORDER}
    cfg=Config(dataset_stage_config(base,p,exports,1,str(tmp_path/'work')))
    path=tmp_path/'resolved.py';write_resolved_config(cfg,path)
    assert Config.fromfile(str(path)).to_dict()==cfg.to_dict()
    with pytest.raises(FileExistsError):write_resolved_config(cfg,path)


def test_teacher_masks_future_classes_before_original_proposal_selection():
    from ldmr_tr3d.dataset_pseudo import configure_teacher_head
    from mmdet3d.models.dense_heads.tr3d_head import TR3DHead
    from mmcv import ConfigDict
    p=DatasetIncrementalProtocol({d:['chair',d] for d in DATASET_ORDER})
    class Head:
        n_classes=len(p.global_classes)
        test_cfg=ConfigDict(nms_pre=1)
        def _bbox_pred_to_bbox(self,points,preds):return points
        def _nms(self,boxes,scores,img_meta):return boxes,scores,scores.argmax(dim=1)
    head=Head();configure_teacher_head(head,p,2)
    old=p.global_classes.index('scannet');future=p.global_classes.index('s3dis')
    logits=torch.full((2,len(p.global_classes)),-20.)
    logits[0,old]=1.;logits[1,old]=-1.;logits[1,future]=20.
    points=torch.tensor([[1.,0,0],[2.,0,0]])
    boxes,scores,labels=TR3DHead._get_bboxes_single(head,[torch.ones(2,8)],[logits],[points],{})
    assert boxes[0,0]==1. and scores[0,future]==0

def test_joint_tr3d_trains_all_exports_without_checkpoint():
    from mmcv import Config
    base=Config.fromfile(str(ROOT/'configs/tr3d/tr3d_sunrgbd-3d-40class.py')).to_dict()
    p=DatasetIncrementalProtocol({d:['chair',d] for d in DATASET_ORDER})
    exports={d:dict(train=d+'_train.pkl',val=d+'_val.pkl') for d in DATASET_ORDER}
    cfg=dataset_stage_config(base,p,exports,6,'/joint',method='joint')
    assert cfg['data']['train']['dataset']['ann_files']==[d+'_train.pkl' for d in DATASET_ORDER]
    assert cfg['load_from'] is None and cfg['custom_hooks'][-1]['joint'] is True
    assert cfg['dataset_incremental']['method']=='joint'
    for stage,previous in [(1,None),(6,'pretrained.pth')]:
        with pytest.raises(ValueError):dataset_stage_config(base,p,exports,stage,'/joint',method='joint',previous_checkpoint=previous)

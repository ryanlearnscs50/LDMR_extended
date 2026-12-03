"""SUN protocol/geometry/policy checks; no CNN or benchmark accuracy claims."""
from pathlib import Path
import pickle
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'adapters'))
from ldmr_unidet3d.sunrgbd import (
    SunRGBD40Protocol, SUN_CONFIGS, policy_sections, voxel_groups, convert_info, restore_v2_instances,
)
from ldmr_unidet3d.protocol import class_protocol
from ldmr_unidet3d.data import stage_records
from ldmr_unidet3d.pseudo import scannet_policy, select_pseudo, write_pseudo, load_pseudo
from ldmr_unidet3d.reviewing import review_boundaries, review_weights
from ldmr_unidet3d.trajectories import make_snapshot


@pytest.mark.parametrize('setting,sizes',list(zip(SUN_CONFIGS,[[8]*5,[20,10,10],[4]*10])))
def test_original_sun_mapping_policies_and_empty_validation(setting,sizes):
    protocol=class_protocol(setting)
    assert isinstance(protocol,SunRGBD40Protocol)
    assert [len(s['class_indices']) for s in protocol.stages]==sizes
    assert len(protocol.names)==len(set(protocol.names))==40 and protocol.box_dim==7
    config=policy_sections(setting)
    assert config['reviewing']['weight_iou_thr']==.5
    assert config['scene_memory_config']['learning_dynamics_design2']['q_metric']=='recall'
    assert config['reviewing']['weight_policy']['eta']==3
    assert scannet_policy(2,setting)['confidence_threshold']==.5
    boundaries=review_boundaries(180,setting)
    assert boundaries[0]==0 and boundaries[-1]==180
    assert len(boundaries)==(8 if len(sizes)==3 else 6)
    empty=dict(sample_idx='empty',ldmr_protocol_id=protocol.identity,instances=[])
    assert stage_records([empty],protocol,1)==[]
    assert stage_records([empty],protocol,1,evaluation=True)==[empty]


def test_grouping_never_uses_annotations_or_color_and_keeps_rows():
    points=np.array([[.01,.01,.01,0,0,0],[.02,.01,.01,1,1,1],[.12,.01,.01,.5,.5,.5]],np.float32)
    groups=voxel_groups(points,.05)
    assert groups.tolist()==[0,0,1]
    changed=points.copy();changed[:,3:]=.2
    np.testing.assert_array_equal(voxel_groups(changed,.05),groups)
    np.testing.assert_array_equal(voxel_groups(points[::-1],.05),groups[::-1])
    for bad in (0,-1,float('nan')):
        with pytest.raises(ValueError):voxel_groups(points,bad)


def test_sun_conversion_preserves_yaw_zero_height_and_explicit_names(tmp_path):
    protocol=SunRGBD40Protocol()
    info=dict(point_cloud=dict(lidar_idx=12,num_features=6),pts_path='points/000012.bin',
        annos=dict(gt_num=1,name=['chair'],**{'class':np.array([0])},
                   gt_boxes_upright_depth=np.array([[1,2,3,4,5,0,.73]])))
    row=convert_info(info,protocol,tmp_path,tmp_path/'groups.bin',.05)
    assert row['instances'][0]['bbox_3d']==[1,2,3,4,5,0,.73]
    assert not any('semantic_mask' in k or 'instance_mask' in k for k in row)
    info['annos']['name']=['table']
    with pytest.raises(ValueError,match='class names'):convert_info(info,protocol,tmp_path,tmp_path/'g.bin',.05)


def test_restore_v2_instances_preserves_order_and_rejects_nonprefix_labels():
    protocol = SunRGBD40Protocol()
    fields = dict(centroid=np.array([1.0000002, 2., 3.]), coeffs=np.array([-.4, 1.2, 0.]),
                  orientation=np.array([0., -1., 0.]))
    cuboids = [SimpleNamespace(classname=name, **fields) for name in ('Chair', 'counter', 'table')]
    scenes = [SimpleNamespace(groundtruth3DBB=[]), SimpleNamespace(groundtruth3DBB=cuboids)]
    box = [1., 2., 3., 2.4, .8, 0., -np.pi / 2]
    prefix = dict(bbox_label_3d=0, bbox_3d=[1.000001, *box[1:]])
    row = dict(sample_idx='000002', instances=[prefix])
    assert restore_v2_instances(row, scenes, protocol) == 1
    assert row['instances'] == [prefix, dict(bbox_label_3d=1, bbox_3d=box)]
    assert restore_v2_instances(row, scenes, protocol) == 0
    row['instances'] = [row['instances'][1]]
    with pytest.raises(ValueError, match='official v2 prefix'):
        restore_v2_instances(row, scenes, protocol)
    row['instances'] = []
    assert restore_v2_instances(row, scenes, protocol) == 2
    assert restore_v2_instances(dict(sample_idx='000001', instances=[]), scenes, protocol) == 0


def test_sun_pseudo_keeps_yaw_uses_class_agnostic_nms_and_roundtrips(tmp_path):
    protocol=SunRGBD40Protocol();policy=scannet_policy(2,protocol.stage_setting)
    record=dict(boxes=[[0,0,1,1,2,1,.7],[0,0,1,1,2,1,.7],[9,0,1,1,1,1,-.3]],
                labels=[0,1,0],scores=[.9,.8,.7])
    selected=select_pseudo(record,np.array([[9,0,1,1,1,1,.2]]),8,policy)
    assert selected['labels'].tolist()==[0]
    np.testing.assert_allclose(selected['boxes'][0,6],.7)
    path=tmp_path/'teacher.json'
    write_pseudo(path,dict(scene=record),protocol,2,teacher_sha256='a'*64,
        train_info_sha256='b'*64,geometry_sha256='c'*64,teacher_config_sha256='d'*64)
    loaded=load_pseudo(path,protocol,2,teacher_sha256='a'*64,train_info_sha256='b'*64,geometry_sha256='c'*64)
    assert loaded['scene']['boxes'].shape==(3,7)
    np.testing.assert_allclose(loaded['scene']['boxes'][:,6],[.7,.7,-.3])


def test_sun_review_uses_recall_at_point_five_and_eta_three():
    protocol=SunRGBD40Protocol();snapshots=[]
    for step,tp in enumerate([1,0]):
        classes={c:dict(tp=tp if c==0 else 0,fp=0,fn=1-tp if c==0 else 0,
            denom=int(c==0),gt_count=int(c==0),tp_count=tp if c==0 else 0,
            dt_count=tp if c==0 else 0,count=int(c==0),q=tp/(1+1e-9) if c==0 else None) for c in range(8)}
        snapshots.append(make_snapshot([dict(scene_id='saved',save_stage=1,classes=classes)],
            protocol=protocol,stage=2,step=step,checkpoint_sha256=str(step)*64,measurement_sha256='c'*64,
            q_metric='recall',iou_thr=.5))
    weights=review_weights(snapshots,protocol)['weights_by_uid']
    assert weights['saved_stage1']==pytest.approx(4.)


def test_sun_metric_owns_scoring_inputs():
    pytest.importorskip('unidet3d')
    import torch
    from mmdet3d.structures import DepthInstance3DBoxes
    from ldmr_unidet3d.sunrgbd_host import LDMRSUNIndoorMetric

    metric = LDMRSUNIndoorMetric(datasets=['sunrgbd'], datasets_classes=[['chair']])
    box = DepthInstance3DBoxes(torch.tensor([[1., 2., 3., 1., 2., 1., 0.]]), box_dim=7)
    labels = np.array([0])
    scores = torch.tensor([.8])
    pred_labels = torch.tensor([0])
    metric.process({}, [dict(lidar_path='test.bin',
                             eval_ann_info=dict(gt_bboxes_3d=box, gt_labels_3d=labels,
                                                sp_pts_mask=np.zeros(16)),
                             pred_instances_3d=dict(bboxes_3d=box, labels_3d=pred_labels,
                                                    scores_3d=scores, points=torch.zeros(16, 6)))])
    box.tensor.zero_()
    labels[0] = 1
    scores.zero_()
    pred_labels.fill_(1)
    truth, observed = metric.results[0]
    assert set(truth) == {'gt_bboxes_3d', 'gt_labels_3d'}
    assert set(observed) == {'bboxes_3d', 'labels_3d', 'scores_3d', 'dataset'}
    assert truth['gt_bboxes_3d'].tensor[0, 0] == observed['bboxes_3d'].tensor[0, 0] == 1
    assert truth['gt_labels_3d'].tolist() == observed['labels_3d'].tolist() == [0]
    assert observed['scores_3d'].item() == pytest.approx(.8)


def test_sun_training_uses_xyz_distance_for_matching_and_regression(tmp_path):
    upstream = pytest.importorskip('unidet3d')
    from mmengine.config import Config
    from mmengine.registry import init_default_scope
    from mmdet3d.registry import MODELS
    from ldmr_unidet3d import sunrgbd_host
    from ldmr_unidet3d.configuration import stage_config

    init_default_scope('mmdet3d')
    config_path = Path(upstream.__file__).resolve().parents[1] / 'configs/unidet3d_1xb8_scannet.py'
    base = Config.fromfile(str(config_path)).to_dict()
    manifest = tmp_path / 'train.pkl'
    manifest.write_bytes(pickle.dumps(dict(data_list=[dict(ldmr_query_grouping=dict(voxel_size=.05))])))
    config = stage_config(base, SunRGBD40Protocol(), 1, train_info=manifest, val_info=tmp_path/'val.pkl',
                          work_dir=tmp_path, memory_mode='none', epochs=75, validation_interval=15)
    criterion = MODELS.build(config['model']['criterion'])
    from ldmr_unidet3d.rotated_diou import rotated_diou_3d_loss
    assert criterion.bbox_loss_rotated.loss is rotated_diou_3d_loss
    box_cost, = [cost for cost in criterion.matcher.costs if hasattr(cost, 'loss_rotated')]
    assert box_cost.loss_rotated.loss is rotated_diou_3d_loss

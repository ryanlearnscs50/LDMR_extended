"""SUN40 oriented-box adaptation around the original UniDet3D detector."""
from copy import deepcopy
from pathlib import Path
import pickle


def stage_config(base, protocol, stage, *, train_info, val_info, work_dir, memory_mode,
                 epochs, validation_interval=15, pseudo_path=None, teacher_sha256=None,
                 crop_path=None, object_policy='ldmr_weighted'):
    if memory_mode not in ('none', 'scene', 'object'):
        raise ValueError('invalid SUN memory mode')
    if (memory_mode == 'object') != (object_policy == 'tr3d_obj'):
        raise ValueError('SUN object replay requires the tr3d_obj policy')
    if bool(crop_path) != (memory_mode == 'object' and stage > 1):
        raise ValueError('later SUN object stages require preceding-stage crops')
    if type(epochs) is not int or epochs < 1 or validation_interval < 1 or epochs%validation_interval:
        raise ValueError('SUN epochs/validation interval must form a complete schedule')
    cfg=deepcopy(base);classes=protocol.decoder_classes(stage)
    records=pickle.loads(Path(train_info).read_bytes())['data_list']
    group=records[0]['ldmr_query_grouping']
    if any(r['ldmr_query_grouping'] != group for r in records):
        raise ValueError('SUN training scenes have inconsistent grouping recipes')
    cfg.update(work_dir=str(work_dir),load_from=None,resume=False)
    cfg['custom_imports']=dict(imports=['unidet3d','ldmr_unidet3d.sunrgbd_host'],allow_failed_imports=False)
    model=cfg['model'];model['type']='LDMRSUNUniDet3D'
    model.update(bbox_by_mask=[False],target_by_distance=[True],use_superpoints=[False],fast_nms=[True])
    model['decoder'].update(datasets=['sunrgbd'],datasets_classes=[classes],angles=[True])
    model['criterion']['datasets']=['sunrgbd'];model['criterion']['matcher']['type']='LDMRUniMatcher'
    model['criterion']['bbox_loss_rotated']['type'] = 'LDMRRotatedIoU3DLoss'
    for cost in model['criterion']['matcher']['costs']:
        if 'loss_rotated' in cost:
            cost['loss_rotated']['type'] = 'LDMRRotatedIoU3DLoss'
    cfg['train_cfg']=dict(type='EpochBasedTrainLoop',max_epochs=epochs,val_interval=validation_interval)
    cfg['param_scheduler']=dict(type='PolyLR',begin=0,end=epochs,power=.9,by_epoch=True)
    cfg.setdefault('default_hooks',{}).setdefault('checkpoint',{}).update(interval=validation_interval,save_last=True)
    cfg.setdefault('custom_hooks',[]).append(dict(type='LDMRProtocolCheckpointHook',stage=stage,stage_setting=protocol.stage_setting))
    cfg['ldmr_protocol']=dict(identity=protocol.identity,stage=stage,stage_setting=protocol.stage_setting,
        memory_mode=memory_mode,pseudo_labels=pseudo_path is not None,reviewing=False,target_mode='boxes',
        object_policy=object_policy,dataset='sunrgbd',box_convention='upright_depth_gravity_obb7',
        grouping=group,superpoint_trimming=False)
    pseudo_options=None
    if pseudo_path:
        from .pseudo import load_pseudo,geometry_digest
        from .sequence import sha256
        records=pickle.loads(Path(train_info).read_bytes())['data_list']
        pseudo_options=dict(path=str(Path(pseudo_path).resolve()),stage=stage,stage_setting=protocol.stage_setting,
            teacher_sha256=teacher_sha256,train_info_sha256=sha256(train_info),geometry_sha256=geometry_digest(records),
            artifact_sha256=sha256(pseudo_path),policy_name='tr3d_obj' if memory_mode=='object' else 'ldmr')
        load_pseudo(pseudo_path,protocol,stage,teacher_sha256=teacher_sha256,
            train_info_sha256=pseudo_options['train_info_sha256'],geometry_sha256=pseudo_options['geometry_sha256'],
            artifact_sha256=pseudo_options['artifact_sha256'],policy_name=pseudo_options['policy_name'],scene_ids=[r['sample_idx'] for r in records])
    load=dict(type='LoadPointsFromFile',coord_type='DEPTH',shift_height=False,use_color=True,
              load_dim=6,use_dim=[0,1,2,3,4,5])
    annotations=dict(type='LoadAnnotations3D_',with_bbox_3d=True,with_label_3d=True,
                     with_mask_3d=False,with_seg_3d=False,with_sp_mask_3d=True)
    compact=dict(type='LDMRCompactSuperpoints')
    normalize=dict(type='NormalizePointsColor_',color_mean=[.5,.5,.5],color_std=.5)
    pack=dict(type='Pack3DDetInputs_',keys=['points','gt_bboxes_3d','gt_labels_3d','sp_pts_mask'],
              meta_keys=['lidar_path','sample_idx','ldmr_scene_id','axis_align_matrix','ldmr_pseudo_count','ldmr_inserted_count'])
    train=[deepcopy(load),deepcopy(annotations),deepcopy(compact),dict(type='GlobalAlignment',rotation_axis=2)]
    if pseudo_options:train.append(dict(type='LDMRMergePseudoBoxes',**pseudo_options))
    if crop_path:
        from .recipes import tr3d_obj_insertion, tr3d_obj_settings
        profile, _ = tr3d_obj_settings(protocol.stage_setting)
        train.append(dict(type='LDMRSUNInsertObjects', bank_path=str(crop_path),
            stage=stage, stage_setting=protocol.stage_setting, voxel_size=group['voxel_size'],
            random_yaw=profile['insertion']['random_yaw'], **tr3d_obj_insertion(protocol.stage_setting)))
    train += [dict(type='RandomFlip3D',sync_2d=False,flip_ratio_bev_horizontal=.5,flip_ratio_bev_vertical=0.),
              dict(type='GlobalRotScaleTrans',rot_range=[-.523599,.523599],scale_ratio_range=[.85,1.15],
                   translation_std=[.1,.1,.1],shift_height=False),deepcopy(normalize),
              dict(type='LDMRBoxTargets',stage=stage,stage_setting=protocol.stage_setting),deepcopy(pack)]
    # Test-mode Det3DDataset carries GT in eval_ann_info for the metric.
    # Loading training boxes here would access the absent ann_info field.
    val_annotations=dict(type='LoadAnnotations3D_',with_bbox_3d=False,with_label_3d=False,
                         with_mask_3d=False,with_seg_3d=False,with_sp_mask_3d=True)
    val_pack=deepcopy(pack)
    val_pack['keys']=['points','sp_pts_mask']
    val=[deepcopy(load),val_annotations,deepcopy(compact),deepcopy(normalize),val_pack]
    for split,path,pipeline in [('train',train_info,train),('val',val_info,val)]:
        dataset=dict(type='LDMRSUNRGBDDataset',ann_file=str(path),data_root='',data_prefix=dict(pts=''),
                     metainfo=dict(classes=classes),pipeline=pipeline,test_mode=split=='val',
                     filter_empty_gt=split=='train',box_type_3d='Depth')
        cfg[split+'_dataloader']['dataset']=dict(type='ConcatDataset_',datasets=[dataset])
    cfg['test_dataloader']=deepcopy(cfg['val_dataloader'])
    cfg['val_evaluator']=dict(type='LDMRSUNIndoorMetric',datasets=['sunrgbd'],datasets_classes=[classes],iou_thr=[.25,.5])
    cfg['test_evaluator']=deepcopy(cfg['val_evaluator'])
    return cfg

"""Reference exposure with explicitly declared TR3D detector adaptations.

Use build_train_loader with the aligned runner; the historical group sampler
has different padding and must not consume this configuration.
"""
from copy import deepcopy
from functools import partial
import runpy
from pathlib import Path
import random
import numpy as np
import torch
from torch.utils.data import DataLoader,DistributedSampler
from mmcv.parallel import collate
from .contract import stage_spec,PROTOCOL_ID


def pipeline(native,classes,training):
    result=[]
    def convert(items):
        for item in items:
            item=deepcopy(item);kind=item['type']
            if kind=='MultiScaleFlipAug3D':
                # Reference evaluation has one unflipped scale only.
                convert(item['transforms'])
            elif kind=='LoadAnnotations3D_':
                if training:result.append(dict(type='LoadAnnotations3D'))
            elif kind=='PointSample_':
                result.append(dict(type='CDCILTR3DPointSample',num_points=item['num_points']))
            elif kind=='NormalizePointsColor_':
                result.append(dict(type='CDCILTR3DColor',mean=item['color_mean'],std=item.get('color_std',127.5)))
            elif kind=='DenormalizePointsColor':
                result.append(dict(type='CDCILTR3DColor',mean=item['color_mean'],std=item['color_std'],inverse=True))
            elif kind in ('LoadPointsFromFile','GlobalAlignment','RandomFlip3D','GlobalRotScaleTrans'):
                result.append(item)
            elif kind.startswith('PointDetClassMapping') or kind in ('PointSegClassMapping','ElasticTransfrom','Pack3DDetInputs_'):
                # Labels/boxes already exported; elastic coordinates and superpoints
                # are UniDet3D-specific inputs, not supported by the TR3D backbone.
                continue
            else:raise ValueError('unmapped native transform: '+kind)
    convert(native)
    result += [dict(type='DefaultFormatBundle3D',class_names=list(classes),with_label=training),
               dict(type='Collect3D',keys=['points','gt_bboxes_3d','gt_labels_3d'] if training else ['points'])]
    if not training:
        # Legacy forward_test expects an outer augmentation dimension, even
        # for the reference's single unflipped pass.
        split=0
        while split<len(result) and result[split]['type'] in ('LoadPointsFromFile','GlobalAlignment'):
            split+=1
        result=result[:split]+[dict(type='MultiScaleFlipAug3D',img_scale=(1333,800),
            pts_scale_ratio=1,flip=False,transforms=result[split:])]
    return result


def stage_config(base,exports,upstream,stage,work_dir,previous=None,seed=0,workers=2):
    spec=stage_spec(stage)
    if (stage>1)!=bool(previous):raise ValueError('later TR3D stages require expanded initialization')
    if type(workers) is not int or workers<0:raise ValueError('workers must be nonnegative')
    source=Path(upstream)/'configs/unidet3d_1xb8_scannet_s3dis_multiscan_3rscan_scannetpp_arkitscenes.py'
    native=runpy.run_path(str(source))
    cfg=deepcopy(base);classes=spec['classes'];domain=spec['dataset']
    suffix=domain
    levels=dict(zip(base['class_names'],base['label2level']))
    cfg['class_names']=classes
    cfg['model']['head'].update(n_classes=len(classes),zero_gradient_bbox_exp=True)
    cfg['model']['head']['assigner']['label2level']=[levels.get(n,0) for n in classes]
    # Detector constructor replaces head.train_cfg with model.train_cfg.
    cfg['model']['train_cfg']=dict(enable_class_masking=False)
    cfg['model']['head']['train_cfg']=dict(enable_class_masking=False)
    cfg['train_pipeline']=pipeline(native['train_pipeline_'+suffix],classes,True)
    cfg['test_pipeline']=pipeline(native['test_pipeline_'+suffix],classes,False)
    common=dict(type='CDCILTR3DDataset',stage=stage)
    cfg['data']=dict(samples_per_gpu=4,workers_per_gpu=workers,
        train=dict(common,ann_file=exports[domain]['train'],pipeline=cfg['train_pipeline']),
        val=dict(common,ann_file=exports[domain]['val'],pipeline=cfg['test_pipeline'],test_mode=True),
        test=dict(common,ann_file=exports[domain]['val'],pipeline=cfg['test_pipeline'],test_mode=True))
    cfg['optimizer']=dict(type='AdamW',lr=.0002,weight_decay=.05)
    cfg['optimizer_config']=dict(type='FiniteOptimizerHook',grad_clip=dict(max_norm=10,norm_type=2))
    cfg['lr_config']=dict(policy='poly',power=.9,min_lr=0.,by_epoch=True,warmup=None)
    cfg['runner']=dict(type='EpochBasedRunner',max_epochs=spec['epochs'])
    cfg['load_from']=str(previous) if previous else None;cfg['resume_from']=None
    cfg['work_dir']=str(work_dir);cfg['seed']=seed
    cfg['custom_imports']=dict(imports=['ldmr_cdcil.tr3d_dataset','ldmr_cdcil.tr3d_transforms',
        'ldmr_tr3d.finite_optimizer'],allow_failed_imports=False)
    cfg['custom_hooks']=[dict(type='EmptyCacheHook',after_iter=True)]
    cfg['checkpoint_config']=dict(interval=32,save_last=True,max_keep_ckpts=3)
    cfg.pop('evaluation',None)
    cfg['cdcil']=dict(base_protocol_id=PROTOCOL_ID,detector='tr3d',stage=stage,
        method='fine_tuning',requires_aligned_loader=True,production_ready=False,
        detector_adaptations=dict(head='sigmoid_no_background',boxes='native_gravity_rotated_TR3D',
            assignment='SUN_name_levels_unknown_zero',initialization='fresh_TR3D_stage1',
            features='RGB_reference_normalization_no_superpoints_or_elastic_coordinates',
            numerical='validated_zero_gradient_bbox_exp'))
    return cfg


def seed_worker(worker_id,workers,rank,seed):
    value=workers*rank+worker_id+seed
    np.random.seed(value);random.seed(value);torch.manual_seed(value)


def build_train_loader(dataset,*,rank,world_size=2,seed=0,workers=2):
    if world_size!=2 or rank not in (0,1):raise ValueError('reference exposure requires two ranks')
    sampler=DistributedSampler(dataset,num_replicas=2,rank=rank,shuffle=True,seed=seed,drop_last=False)
    return DataLoader(dataset,batch_size=4,sampler=sampler,num_workers=workers,drop_last=False,
        collate_fn=partial(collate,samples_per_gpu=4),
        worker_init_fn=partial(seed_worker,workers=workers,rank=rank,seed=seed),
        persistent_workers=workers>0)

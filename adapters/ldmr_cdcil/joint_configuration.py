"""Joint upper bounds: native joint exposure, uniform full-union labels."""
from copy import deepcopy
from .contract import ORDER,stage_spec
from .joint_contract import contract,identity


def tr3d_config(base,exports,upstream,work_dir,seed=0,workers=2):
    from .tr3d_configuration import stage_config,pipeline
    c=contract('tr3d');classes=stage_spec(6)['classes']
    cfg=stage_config(base,exports,upstream,6,work_dir,previous='unused',seed=seed,workers=workers)
    children=[]
    for stage,domain in enumerate(ORDER,1):
        child=stage_config(base,exports,upstream,stage,work_dir,previous='unused' if stage>1 else None,workers=workers)['data']['train']
        child['type']='CDCILTR3DJointSource'
        for step in child['pipeline']:
            if step['type']=='DefaultFormatBundle3D':step['class_names']=classes
        children.append(child)
    cfg['data']['train']=dict(type='CDCILTR3DJointDataset',datasets=children)
    cfg['model']['head']['type']='CDCILTR3DJointHead'
    cfg['runner']['max_epochs']=c['epochs'];cfg['load_from']=None
    cfg['cdcil']=dict(method='joint',detector='tr3d',joint_protocol_id=identity('tr3d'),contract=c)
    cfg['custom_imports']['imports'].append('ldmr_cdcil.tr3d_joint_dataset')
    cfg['custom_imports']['imports'].append('ldmr_cdcil.tr3d_joint_head')
    return cfg


def unidet_config(roots,upstream,backbone,work_dir,seed=0,workers=2):
    from .configuration import activate,localize
    activate(upstream)
    from incremental.config_builders import load_joint_cfg,_finalize_train_cfg
    cfg=load_joint_cfg();c=contract('unidet3d')
    # Joint training uses the native per-dataset label columns and canonical
    # targets. Full revealed-vocabulary negatives belong to incremental FT.
    for entry in cfg.train_dataloader.dataset.datasets:
        if entry['type']!='ScanNetDetDataset':entry['filter_empty_gt']=False
        for step in entry['pipeline']:
            if step['type']=='PointDetClassMappingS3DIS':step['type']='DatasetReplayS3DISMapping'
    cfg=localize(cfg,roots,workers);cfg.train_dataloader.batch_size=4
    _finalize_train_cfg(cfg,seed,c['epochs'],c['epochs']+1,None,ckpt_interval=32,load_from=str(backbone))
    cfg.custom_imports.imports.append('ldmr_unidet3d.dataset_transforms')
    cfg.custom_imports.imports.append('ldmr_cdcil.joint_host')
    import ldmr_cdcil.joint_host
    cfg.model.type='CDCILJointUniDet3D'
    import ldmr_unidet3d.dataset_transforms
    cfg.default_hooks.checkpoint.pop('save_best',None);cfg.default_hooks.checkpoint.pop('rule',None)
    # Report only the separate two-pass uniform evaluator, never oracle/native heads.
    cfg.val_dataloader=None;cfg.val_evaluator=None;cfg.val_cfg=None
    cfg.work_dir=str(work_dir);cfg.launcher='pytorch';cfg.resume=False
    cfg.cdcil=dict(method='joint',detector='unidet3d',joint_protocol_id=identity('unidet3d'),contract=c)
    return cfg

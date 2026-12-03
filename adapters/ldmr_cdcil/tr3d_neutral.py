"""TR3D export to the pinned reference's neutral pooled-scoring interface.

Local native GT is explicitly identified; it is not the unretrieved reference
binary. Rotated predictions are enveloped for the five axis-aligned domains.
"""
import argparse
import json
from pathlib import Path
import random
import numpy as np
import torch
from .contract import ORDER,VAL_SCENES,stage_spec,REFERENCE,PROTOCOL_ID
from .preflight import sha256
from .labels import remap
from .tr3d_pseudo import validate_teacher,READOUT,method_id as incremental_method_id

def method_id(method):
    if method=="joint":
        from .joint_contract import identity
        return identity("tr3d")
    return incremental_method_id(method)



def neutral_record(domain,path,gravity_boxes,labels,scores):
    from .reference.protocol.neutral_format import make_record,scene_key
    from ldmr_unidet3d.dataset_pseudo import aabb_envelopes
    boxes=np.asarray(gravity_boxes,dtype=np.float32)
    labels=np.asarray(labels);scores=np.asarray(scores,dtype=np.float32)
    if (domain not in ORDER or boxes.ndim!=2 or boxes.shape[1] not in (6,7)
            or labels.shape!=(len(boxes),) or labels.dtype.kind not in 'iu'
            or scores.shape!=(len(boxes),) or not np.isfinite(boxes).all()
            or not np.isfinite(scores).all() or np.any(boxes[:,3:6]<0)
            or np.any((scores<0)|(scores>1)) or np.any(labels<0)):
        raise ValueError('invalid neutral native record')
    if domain!='arkitscenes':boxes=aabb_envelopes(boxes)
    boxes=boxes.copy();boxes[:,2]-=boxes[:,5]/2
    return make_record(domain,scene_key(path),boxes,scores,labels,domain=='arkitscenes')


def export(base,exports,upstream,checkpoint,output,method='pseudo',seed=0,scene_limit=None,stage=6):
    from mmcv import Config
    from mmcv.parallel import MMDataParallel,collate
    from mmdet3d.datasets import build_dataset
    from mmdet3d.models import build_model
    from .tr3d_configuration import stage_config
    from .reference.protocol.neutral_format import write
    from . import tr3d_dataset,tr3d_transforms
    from ldmr_unidet3d.sequence import verify_hashes
    if stage not in (1,6) or (method=='joint' and stage!=6):
        raise ValueError('export supports incremental stage1 or final stage6 only')
    out=Path(output).resolve();out.mkdir(parents=True,exist_ok=False)
    checkpoint=Path(checkpoint).resolve();state=torch.load(checkpoint,map_location='cpu')
    if scene_limit is not None and (type(scene_limit) is not int or scene_limit<1):
        raise ValueError('diagnostic scene limit must be positive')
    if method=='joint':
        from .joint_contract import validate_completed
        if scene_limit is None:validate_completed(state.get('meta',{}),'tr3d')
    else:validate_teacher(state,stage,method,diagnostic=scene_limit is not None)
    dependencies={str(checkpoint):sha256(checkpoint)}
    root=Path(__file__).resolve().parents[2]
    for folder in ('adapters','mmdet3d','configs'):
        dependencies.update({str(p):sha256(p) for p in (root/folder).rglob('*.py')})
    config=stage_config(base,exports,upstream,stage,out/'unused',previous=checkpoint if stage>1 else None,workers=0)
    config['model']['test_cfg']=dict(READOUT)
    model=build_model(Config(config).model);model.load_state_dict(state['state_dict'],strict=True)
    model=MMDataParallel(model.cuda(),device_ids=[0]);model.eval()
    datasets=[];gts=[];canonical={};seen=set()
    domains=ORDER[:stage]
    for dataset_stage,domain in enumerate(domains,1):
        cfg=stage_config(base,exports,upstream,dataset_stage,out/'unused',previous=checkpoint if dataset_stage>1 else None,workers=0)
        ds=build_dataset(cfg['data']['test']);datasets.append(ds)
        canonical[domain]=list(ds.protocol.classes[domain])
        file=Path(exports[domain]['val']);dependencies[str(file.resolve())]=sha256(file)
        for row in ds.data_infos[:scene_limit]:
            path=row['lidar_points']['lidar_path'];dependencies[str(Path(path).resolve())]=sha256(path)
            ann=row['annos'];labels=remap(np.asarray(ann['class']),ds.protocol.global_classes,canonical[domain])
            rec=neutral_record(domain,path,ann['gt_boxes_upright_depth'],labels,np.ones(len(labels)))
            key=(domain,rec['scene'])
            if key in seen:raise ValueError('duplicated neutral validation identity')
            seen.add(key);gts.append(rec)
    if scene_limit is None and len(gts)!=sum(VAL_SCENES[:stage]):raise ValueError('neutral export requires full validation population')
    classes=stage_spec(stage)['classes'];gt=out/'local_native_gt.pkl'
    write(gt,gts,classes,kind='gt',box_type_3d='Depth',datasets=list(domains),
        datasets_canonical_classes=canonical,label_space='canonical per dataset',
        provenance='local native exports; reference binary parity unverified')
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    passes=[]
    with torch.inference_mode():
        for pass_index in range(2):
            records=[]
            for domain,ds in zip(domains,datasets):
                for index,row in enumerate(ds.data_infos[:scene_limit]):
                    result=model(return_loss=False,rescale=True,**collate([ds[index]],samples_per_gpu=1))[0]
                    boxes=result['boxes_3d'];labels=result['labels_3d'].cpu().numpy()
                    if np.any(labels>=len(classes)):raise ValueError('prediction outside unified vocabulary')
                    gravity=torch.cat((boxes.gravity_center,boxes.tensor[:,3:]),1).cpu().numpy()
                    records.append(neutral_record(domain,row['lidar_points']['lidar_path'],gravity,
                                                  labels,result['scores_3d'].cpu().numpy()))
            path=out/f'pred_pass{pass_index}.pkl'
            write(path,records,classes,kind='pred',box_type_3d='Depth')
            passes.append(dict(path=str(path),sha256=sha256(path)))
    verify_hashes(dependencies,'TR3D neutral export input')
    receipt=dict(status='export_complete_scoring_pending',protocol_id=PROTOCOL_ID,detector='tr3d',
        method=method,method_id=method_id(method),stage=stage,passes=passes,analysis_only=scene_limit is not None,validation_scenes=len(gts),
        checkpoint=str(checkpoint),checkpoint_sha256=sha256(checkpoint),
        gt=str(gt),gt_sha256=sha256(gt),reference_binary_gt_parity='not_verified',
        prediction_geometry='ARKit rotated; other domains AABB envelope',dependencies=dependencies)
    (out/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');return receipt


def main():
    from mmcv import Config
    p=argparse.ArgumentParser()
    for key in ('base','exports','upstream','checkpoint','output'):p.add_argument('--'+key,required=True)
    p.add_argument('--method',choices=['fine_tuning','pseudo','ldmr','tr3d_obj','joint'],default='pseudo');p.add_argument('--seed',type=int,default=0)
    p.add_argument('--analysis-scene-limit',type=int)
    p.add_argument('--stage',type=int,choices=[1,6],default=6)
    a=p.parse_args();export(Config.fromfile(a.base).to_dict(),json.loads(Path(a.exports).read_text()),
        a.upstream,a.checkpoint,a.output,a.method,a.seed,a.analysis_scene_limit,a.stage)


if __name__=='__main__':main()

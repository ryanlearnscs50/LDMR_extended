"""Collect a preceding TR3D model over every current-domain training scene."""
import json
import random
from pathlib import Path
import numpy as np
import torch
from .contract import stage_spec
from .contexts import prediction_context
from .preflight import sha256
from .tr3d_pseudo import READOUT, validate_teacher, write


def collect(base, exports, upstream, stage, checkpoint, output, *, scene_limit=None,
            teacher_method='fine_tuning', seed=0):
    from mmcv import Config
    from mmcv.parallel import MMDataParallel, collate
    from mmdet3d.datasets import build_dataset
    from mmdet3d.models import build_model
    from .tr3d_configuration import stage_config
    from . import tr3d_dataset, tr3d_transforms
    spec=stage_spec(stage)
    if stage == 1 or (scene_limit is not None and (type(scene_limit) is not int or scene_limit < 1)):
        raise ValueError('later stage and positive diagnostic scene limit required')
    diagnostic=scene_limit is not None
    checkpoint_digest=sha256(checkpoint)
    state=torch.load(checkpoint,map_location='cpu')
    validate_teacher(state,stage-1,teacher_method,diagnostic)
    out=Path(output).resolve();out.mkdir(parents=True,exist_ok=False)
    cfg=stage_config(base,exports,upstream,stage,out/'unused',previous=checkpoint,workers=0)
    teacher_cfg=stage_config(base,exports,upstream,stage-1,out/'unused',
        previous=checkpoint if stage>2 else None,workers=0)
    teacher_cfg['model']['test_cfg']=dict(READOUT)
    config=out/'teacher_config.json'
    config.write_text(json.dumps(dict(model=teacher_cfg['model'],pipeline=cfg['test_pipeline'],seed=seed,
        teacher_context=prediction_context(stage-1,[spec['dataset']])),indent=2)+'\n')
    data=dict(cfg['data']['train'],pipeline=cfg['test_pipeline'])
    ds=build_dataset(data);val=build_dataset(cfg['data']['val'])
    paths=[str(Path(r['lidar_points']['lidar_path']).resolve()) for r in ds.data_infos]
    validation={str(Path(r['lidar_points']['lidar_path']).resolve()) for r in val.data_infos}
    if len(paths)!=spec['train_scenes'] or len(set(paths))!=len(paths) or set(paths)&validation:
        raise ValueError('training pool incomplete, duplicated, or overlaps validation')
    # Hash dependencies before inference and verify again before publication.
    sources=list(Path(__file__).parent.rglob('*.py'))
    repo=Path(__file__).resolve().parents[2]
    sources+=list((repo/'adapters/ldmr_tr3d').glob('*.py'))
    sources+=list((repo/'adapters/ldmr_unidet3d').glob('*.py'))
    sources+=list((repo/'mmdet3d').rglob('*.py'))
    sources+=[repo/'configs/incremental/scannet/tr3d_dynamic_head_s5_pseudo_memory_ld_design2_reviewing.py',
              Path(upstream)/'configs/unidet3d_1xb8_scannet_s3dis_multiscan_3rscan_scannetpp_arkitscenes.py']
    domain=spec['dataset'];annotations=[exports[domain][s] for s in ('train','val')]
    import pickle
    for file in list(annotations):
        annotations.extend(pickle.loads(Path(file).read_bytes())['annotations_sha256'])
    points=paths[:scene_limit] if diagnostic else paths
    dependencies={str(Path(p).resolve()):sha256(p) for p in sources+annotations+points+[config,checkpoint]}
    model=build_model(Config(teacher_cfg).model)
    model.load_state_dict(state['state_dict'],strict=True)
    if any(not torch.equal(v,model.state_dict()[k]) for k,v in state['state_dict'].items()):
        raise ValueError('teacher changed on actual loading')
    tensors=len(state['state_dict']);del state
    model=MMDataParallel(model.cuda(),device_ids=[0]);model.eval()
    predictions={}
    with torch.inference_mode():
        for index,path in enumerate(points):
            random.seed(seed+index);np.random.seed(seed+index);torch.manual_seed(seed+index)
            # Bypass the training partition draw: each full-pool index exactly once.
            sample=ds.prepare_test_data(index)
            if set(sample)!={'points','img_metas'}: raise ValueError('teacher input contains targets')
            result=model(return_loss=False,rescale=True,**collate([sample],samples_per_gpu=1))[0]
            boxes=result['boxes_3d']
            predictions[path]=dict(boxes=torch.cat((boxes.gravity_center,boxes.tensor[:,3:]),1).cpu().numpy(),
                labels=result['labels_3d'].cpu().numpy(),scores=result['scores_3d'].cpu().numpy())
    for path,digest in dependencies.items():
        if sha256(path)!=digest: raise ValueError('teacher collection input changed: '+path)
    artifact=out/'pseudo.json'
    digest=write(artifact,stage,predictions,points,checkpoint,config,annotations,sources,
                 analysis_only=diagnostic,teacher_method=teacher_method)
    receipt=dict(status='complete',analysis_only=diagnostic,stage=stage,detector='tr3d',
        full_training_scenes=len(paths),collected_scenes=len(points),artifact=str(artifact),
        artifact_sha256=digest,teacher_sha256=checkpoint_digest,teacher_method=teacher_method,
        teacher_tensors_verified=tensors,seed=seed,source_inputs=dependencies)
    (out/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    return receipt


def main():
    import argparse
    from mmcv import Config
    p=argparse.ArgumentParser()
    for key in ('base','exports','upstream','checkpoint','output'):p.add_argument('--'+key,required=True)
    p.add_argument('--stage',type=int,required=True)
    p.add_argument('--analysis-scene-limit',type=int)
    p.add_argument('--teacher-method',choices=['fine_tuning','pseudo','ldmr','tr3d_obj'],default='fine_tuning')
    p.add_argument('--seed',type=int,default=0)
    a=p.parse_args()
    collect(Config.fromfile(a.base).to_dict(),json.loads(Path(a.exports).read_text()),a.upstream,
        a.stage,a.checkpoint,a.output,scene_limit=a.analysis_scene_limit,teacher_method=a.teacher_method,seed=a.seed)


if __name__=='__main__':main()

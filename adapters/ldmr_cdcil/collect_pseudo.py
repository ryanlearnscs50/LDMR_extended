"""Collect raw previous-stage predictions over the full current training pool.

Run in the UniDet3D environment under one-process torchrun (native SyncBN
requires a process group). Full collection requires a completed checkpoint of
the explicitly requested FT or pseudo method; diagnostics are isolated.
"""
from copy import deepcopy
import json
import os
from pathlib import Path
import pickle
import random
import numpy as np
import torch
from .contract import REFERENCE, stage_spec, validate_checkpoint_metadata
from .configuration import training_config
from .method_inference import teacher_model_config
from .pseudo_artifact import write
from .preflight import sha256
from .methods import method_id, validate_completed


def collect(stage, roots, checkpoint, output, *, scene_limit=None, seed=0, teacher_method='fine_tuning'):
    from mmengine import Config
    from mmengine.dataset import pseudo_collate
    from mmengine.registry import init_default_scope
    from mmengine.runner import load_checkpoint
    from mmdet3d.registry import DATASETS, MODELS
    from incremental.config_builders import dataset_registry, load_joint_cfg
    import ldmr_unidet3d.transforms  # compact geometry-only superpoint groups
    from ldmr_unidet3d.dataset_geometry import (geometry_record, geometry_dataset,
                                               validate_geometry_sample)
    spec = stage_spec(stage)
    if stage == 1 or (scene_limit is not None and (type(scene_limit) is not int or scene_limit < 1)):
        raise ValueError('later stage and positive diagnostic scene limit required')
    if not torch.distributed.is_initialized() or torch.distributed.get_world_size() != 1:
        raise ValueError('teacher collection needs one initialized process')
    init_default_scope('mmdet3d')
    diagnostic = scene_limit is not None
    ckpt = torch.load(checkpoint, map_location='cpu')
    if not diagnostic:
        validate_completed(ckpt.get('meta', {}), stage-1, teacher_method)
    checkpoint_digest = sha256(checkpoint)
    out = Path(output).resolve(); out.mkdir(parents=True, exist_ok=False)
    cfg = training_config(stage, roots, out/'unused_train', checkpoint, previous=checkpoint, workers=0)
    annotations, infos, validation = [], [], set()
    for split in ('train', 'val'):
        ds = DATASETS.build(cfg[split+'_dataloader'].dataset)
        for child in ds.datasets:
            annotations.append(child.ann_file)
            n = len(child.data_address) if child.serialize_data else len(child.data_list)
            for i in range(n):
                info = child.get_data_info(i)
                point = str(Path(info['lidar_points']['lidar_path']).resolve())
                if split == 'train':
                    info['lidar_path'] = point
                    infos.append(info)
                else:
                    validation.add(point)
    paths = [i['lidar_path'] for i in infos]
    if len(paths) != spec['train_scenes'] or len(set(paths)) != len(paths) or set(paths) & validation:
        raise ValueError('current full training pool differs or overlaps validation')
    if diagnostic:
        infos = infos[:scene_limit]
    model_cfg, context = teacher_model_config(stage)
    config_path = out/'teacher_config.py'
    Config(dict(model=model_cfg, teacher_context=context, seed=seed)).dump(str(config_path))
    model = MODELS.build(model_cfg)
    model.init_weights()
    load_checkpoint(model, str(checkpoint), map_location='cpu', strict=True)
    actual = model.state_dict()
    if set(actual) != set(ckpt['state_dict']) or any(not torch.equal(actual[k].cpu(), ckpt['state_dict'][k]) for k in actual):
        raise ValueError('teacher tensors differ after actual loading')
    model.cuda().eval()
    registry = dataset_registry(load_joint_cfg())
    geometry = [geometry_record(i) for i in infos]
    manifest_path = out/'geometry.pkl'
    with manifest_path.open('wb') as stream:
        pickle.dump(dict(metainfo={}, data_list=geometry), stream)
    dataset = geometry_dataset(manifest_path, registry[spec['dataset']]['val_entry']['pipeline'])
    predictions = {}
    with torch.inference_mode():
        for index, info in enumerate(infos):
            random.seed(seed+index); np.random.seed(seed+index); torch.manual_seed(seed+index)
            sample = dataset[index]
            validate_geometry_sample(sample)
            if sample['data_samples'].lidar_path != info['lidar_path']:
                raise ValueError('teacher loaded the wrong scene')
            batch = model.data_preprocessor(pseudo_collate([sample]), training=False)
            result = model(**batch, mode='predict')[0].pred_instances_3d
            predictions[info['lidar_path']] = dict(
                boxes=torch.cat((result.bboxes_3d.gravity_center, result.bboxes_3d.tensor[:,3:]),1).cpu().numpy(),
                labels=result.labels_3d.cpu().numpy(), scores=result.scores_3d.cpu().numpy())
    if sha256(checkpoint) != checkpoint_digest:
        raise ValueError('teacher changed during collection')
    # Include executing adapter/reference/upstream sources, not only a label receipt.
    import unidet3d
    sources = list(REFERENCE.parent.parent.rglob('*.py')) + list(Path(unidet3d.__file__).parent.rglob('*.py'))
    repo = REFERENCE.parent.parent.parent
    sources += [repo/'mmdet3d/datasets/pseudo_label_utils.py',
                repo/'configs/incremental/scannet/tr3d_dynamic_head_s5_pseudo_memory_ld_design2_reviewing.py']
    artifact = out/'pseudo.json'
    digest = write(artifact, stage, predictions, [i['lidar_path'] for i in infos], checkpoint,
                   config_path, annotations, [i['super_pts_path'] for i in infos], sources,
                   analysis_only=diagnostic, teacher_method=teacher_method)
    receipt = dict(status='complete', analysis_only=diagnostic, stage=stage,
        full_training_scenes=len(paths), collected_scenes=len(infos), artifact=str(artifact),
        artifact_sha256=digest, teacher_sha256=checkpoint_digest, teacher_context=context,
        teacher_tensors_verified=len(actual), seed=seed, teacher_method=teacher_method,
        teacher_method_id=method_id(teacher_method))
    (out/'receipt.json').write_text(json.dumps(receipt, indent=2)+'\n')
    return receipt


def main():
    import argparse
    from .configuration import activate
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', type=int, required=True)
    parser.add_argument('--roots', required=True)
    parser.add_argument('--upstream', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--analysis-scene-limit', type=int)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--teacher-method', choices=['fine_tuning','pseudo','ldmr','tr3d_obj'], default='fine_tuning')
    args = parser.parse_args()
    activate(args.upstream)
    import unidet3d, incremental
    from mmengine.dist import init_dist
    init_dist('pytorch')
    try:
        collect(args.stage, json.loads(Path(args.roots).read_text()), args.checkpoint,
                args.output, scene_limit=args.analysis_scene_limit, seed=args.seed, teacher_method=args.teacher_method)
    finally:
        torch.distributed.destroy_process_group()


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Freeze a completed original TR3D teacher on the incoming native domain.

Launch detached using the legacy interpreter. Inference receives points only;
the native GT remains outside the model and is used later for conflict filtering.
"""
import argparse
import json
from pathlib import Path
import pickle
import sys
import tempfile

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO/'adapters'), str(REPO/'configs/_base_/class_mappings')]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('exports-json','teacher-config','output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--stage', type=int, required=True)
    parser.add_argument('--seed', type=int, default=200)
    parser.add_argument('--diagnostic-scene-limit', type=int)
    parser.add_argument('--preflight-only', action='store_true')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('output exists; refusing to overwrite teacher evidence')
    if not args.preflight_only and args.checkpoint is None:
        parser.error('detector inference requires the preceding final checkpoint')
    import numpy as np
    import torch
    from mmcv import Config
    from mmcv.parallel import MMDataParallel
    from mmcv.runner import load_checkpoint
    from mmcv.utils import import_modules_from_strings
    from mmdet.apis import set_random_seed
    from mmdet3d.apis import single_gpu_test
    from mmdet3d.datasets import build_dataset, build_dataloader
    from mmdet3d.models import build_model
    from ldmr_unidet3d.dataset_protocol import DatasetIncrementalProtocol
    from ldmr_unidet3d.dataset_pseudo import dataset_pseudo_policy, load_dataset_pseudo
    from ldmr_unidet3d.sequence import sha256, verify_hashes
    from ldmr_tr3d.dataset_pseudo import teacher_dataset_config, configure_teacher_head
    cfg = Config.fromfile(str(args.teacher_config))
    exports = json.loads(args.exports_json.read_text())
    current_export = Path(exports[cfg.dataset_incremental.current_dataset]['train'])
    native = pickle.loads(current_export.read_bytes())
    protocol = DatasetIncrementalProtocol(native['dataset_classes'])
    item = teacher_dataset_config(cfg, exports, protocol, args.stage, args.diagnostic_scene_limit)
    import_modules_from_strings(**cfg.custom_imports)
    set_random_seed(args.seed)
    annotation = Path(item['ann_files'][0])
    payload = pickle.loads(annotation.read_bytes())
    if payload.get('split') != 'train' or payload.get('dataset') != protocol.current_dataset(args.stage):
        raise ValueError('TR3D teacher requires incoming native training export')
    annotations = {str(p.resolve()):sha256(p) for p in (args.exports_json, annotation)}
    annotations.update(payload['annotations_sha256'])
    dataset = build_dataset(item)
    ids = [r['lidar_points']['lidar_path'] for r in dataset.data_infos]
    if len(ids) != len(set(ids)) or not ids:
        raise ValueError('TR3D teacher must retain exact unique scene coverage')
    geometry = {path:sha256(path) for path in ids}
    sources = list((REPO/'adapters').rglob('*.py')) + list((REPO/'mmdet3d').rglob('*.py'))
    sources += [REPO/'configs/incremental/scannet/tr3d_dynamic_head_s5_pseudo_memory_ld_design2_reviewing.py']
    hashes = {str(p.resolve()):sha256(p) for p in sources}
    config_hash = sha256(args.teacher_config)
    def verify():
        for manifest in (annotations, geometry, hashes):
            verify_hashes(manifest, 'TR3D teacher inputs/sources')
        if sha256(args.teacher_config) != config_hash:
            raise ValueError('TR3D teacher config changed')
    verify()
    model = build_model(cfg.model)
    configure_teacher_head(model.head, protocol, args.stage)
    if args.preflight_only:
        sample = dataset[0]
        if set(sample) != {'points','img_metas'}:
            raise ValueError('TR3D teacher pipeline exposed annotation targets')
        verify()
        result = dict(status='preflight_passed',scope='Native original TR3D model build and annotation-free input pipeline only; no CNN predictions',
            scenes=len(dataset), model_type=type(model).__name__, n_classes=model.head.n_classes,
            input_fields=sorted(sample), annotations=annotations, geometry=geometry,
            sources=hashes, teacher_config_sha256=config_hash)
    else:
        checkpoint_hash = sha256(args.checkpoint)
        checkpoint = load_checkpoint(model, str(args.checkpoint), map_location='cpu', strict=True)
        meta = checkpoint.get('meta', {})
        from ldmr_tr3d.configuration import validate_checkpoint_method
        validate_checkpoint_method(meta, cfg.dataset_incremental.method)
        if (meta.get('dataset_incremental_protocol_id') != protocol.identity
                or meta.get('dataset_incremental_stage') != args.stage - 1
                or meta.get('epoch') != cfg.runner.max_epochs):
            raise ValueError('TR3D teacher requires the preceding completed stage checkpoint')
        if any(not torch.isfinite(v).all() or not torch.equal(v.cpu(),checkpoint['state_dict'][k].cpu()) for k,v in model.state_dict().items()):
            raise ValueError('TR3D teacher weights were not loaded exactly')
        del checkpoint
        model.requires_grad_(False)
        loader = build_dataloader(dataset, samples_per_gpu=1, workers_per_gpu=0, dist=False, shuffle=False)
        results = single_gpu_test(MMDataParallel(model.cuda(),device_ids=[0]),loader)
        if len(results) != len(ids):
            raise ValueError('TR3D teacher predictions dropped native scenes')
        eligible = protocol.pseudo_classes(args.stage)
        predictions = {}
        for key,prediction in zip(ids,results):
            labels = prediction['labels_3d'].cpu().numpy()
            keep = np.isin(labels,eligible)
            box = prediction['boxes_3d']
            boxes = torch.cat((box.gravity_center,box.tensor[:,3:]),dim=1).cpu().numpy()
            predictions[key] = dict(boxes=boxes[keep].tolist(),labels=labels[keep].tolist(),
                scores=prediction['scores_3d'].cpu().numpy()[keep].tolist())
        verify()
        if sha256(args.checkpoint) != checkpoint_hash:
            raise ValueError('TR3D teacher checkpoint changed')
        result = dict(version=1, protocol_id=protocol.identity, stage=args.stage,teacher_stage=args.stage-1,
            teacher_backbone='TR3D',teacher_input_fields=['points'],teacher_sha256=checkpoint_hash,
            teacher_config_sha256=config_hash,global_classes=list(protocol.global_classes),
            eligible_global_ids=list(eligible),coordinates='native_depth_gravity',policy=dataset_pseudo_policy(args.stage),
            annotations=annotations,geometry=geometry,superpoints={},sources=hashes,predictions=predictions)
        if args.diagnostic_scene_limit is not None:
            result['diagnostic_scene_limit'] = args.diagnostic_scene_limit
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as directory:
        temporary = Path(directory)/'teacher.json'
        temporary.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        if not args.preflight_only:
            load_dataset_pseudo(temporary,protocol,args.stage,checkpoint_hash,teacher_backbone='TR3D')
        import os
        os.link(temporary,args.output)


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Freeze an old-stage UniDet3D teacher on the incoming dataset's geometry.

Use detached execution. No annotation boxes or semantic/instance masks enter
the inference dataset. Class projections cover previously learned names;
only old-only names absent from current annotations are retained as pseudo GT.
"""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import pickle
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


from ldmr_unidet3d.dataset_geometry import (
    inference_pipeline, geometry_record, geometry_dataset)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('upstream-root', 'roots-json', 'teacher-config', 'checkpoint', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--stage', type=int, required=True)
    parser.add_argument('--seed', type=int, default=200)
    parser.add_argument('--diagnostic-scene-limit', type=int)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('pseudo output exists; refusing to overwrite')
    sys.path.insert(0, str(args.upstream_root.absolute()))
    import numpy as np
    import torch
    from mmengine.config import Config
    from mmengine.dataset import pseudo_collate
    from mmengine.registry import init_default_scope
    from mmengine.runner import set_random_seed
    from mmdet3d.registry import DATASETS, MODELS
    from ldmr_unidet3d import dataset_host
    from ldmr_unidet3d.dataset_configuration import protocol_from_config
    from ldmr_unidet3d.dataset_protocol import native_dataset_from_path
    from ldmr_unidet3d.dataset_pseudo import (POLICY_SOURCE, dataset_pseudo_policy,
                                              load_dataset_pseudo)
    from ldmr_unidet3d.sequence import sha256, verify_hashes
    init_default_scope('mmdet3d')
    set_random_seed(args.seed)
    cfg = Config.fromfile(str(args.teacher_config))
    protocol = protocol_from_config(cfg)
    current = protocol.current_dataset(args.stage)
    if args.stage < 2 or cfg.dataset_incremental.stage != args.stage - 1 or cfg.dataset_incremental.protocol_id != protocol.identity:
        raise ValueError('teacher config must describe the preceding dataset stage')
    checkpoint = torch.load(args.checkpoint, map_location='cpu')
    if checkpoint.get('meta', {}).get('epoch') != cfg.train_cfg.max_epochs:
        raise ValueError('teacher must be the final epoch of its stage')
    model = MODELS.build(cfg.model)
    teacher_method = cfg.dataset_incremental.get('method')
    dataset_host.validate_dataset_checkpoint(checkpoint, model.state_dict(), protocol.identity, args.stage - 1,
        'tr3d_obj' if teacher_method == 'tr3d_obj' else None)
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    # Verify native sparse modules actually loaded, including versioned layouts.
    if any(not torch.equal(v.cpu(), checkpoint['state_dict'][k].cpu()) for k, v in model.state_dict().items()):
        raise ValueError('teacher weights did not load exactly')
    del checkpoint
    previous_names = list(protocol.seen_classes(args.stage - 1))
    global_ids = [protocol.global_classes.index(n) for n in previous_names]
    slot = model.decoder.datasets.index(current)
    model.decoder.datasets_cls_idxs[slot] = global_ids + [-1]
    # A ScanNet-only teacher has never optimized yaw; keep its learned AABB
    # geometry on the first rotated domain instead of using random yaw outputs.
    seen_slots = [model.decoder.datasets.index(d) for d in protocol.seen_datasets(args.stage - 1)]
    if not any(model.decoder.angles[i] for i in seen_slots):
        model.decoder.angles[slot] = False
    model.cuda().eval().requires_grad_(False)
    roots = json.loads(args.roots_json.read_text())
    native = Config.fromfile(str(args.upstream_root /
        'configs/unidet3d_1xb8_scannet_s3dis_multiscan_3rscan_scannetpp_arkitscenes.py'))
    templates = {native_dataset_from_path(t['data_root']): t for t in native.val_dataloader.dataset.datasets}
    records, annotations = [], {}
    for original in native.train_dataloader.dataset.datasets:
        if native_dataset_from_path(original['data_root']) != current:
            continue
        item = deepcopy(original)
        item.update(data_root=roots[current], pipeline=[])
        item.pop('partition', None)
        dataset = DATASETS.build(item)
        annotations[str(Path(dataset.ann_file).absolute())] = sha256(dataset.ann_file)
        count = len(dataset)
        if args.diagnostic_scene_limit is not None:
            if args.diagnostic_scene_limit < 1:
                parser.error('diagnostic scene limit must be positive')
            count = min(count, args.diagnostic_scene_limit)
        records += [geometry_record(dataset.get_data_info(i)) for i in range(count)]
    ids = [str(Path(r['lidar_path']).absolute()) for r in records]
    if len(set(ids)) != len(ids):
        raise ValueError('teacher incoming dataset contains duplicate point paths')
    geometry = {path: sha256(path) for path in ids}
    superpoints = {r['super_pts_path']: sha256(r['super_pts_path']) for r in records}
    sources = {str(p.absolute()): sha256(p) for p in [Path(__file__), POLICY_SOURCE,
        Path(dataset_host.__file__), Path(__file__).parents[1] / 'ldmr_unidet3d/dataset_pseudo.py',
        Path(__file__).parents[1] / 'ldmr_unidet3d/dataset_geometry.py',
        Path(__file__).parents[2] / 'mmdet3d/datasets/pseudo_label_utils.py']}
    teacher_hash, config_hash = sha256(args.checkpoint), sha256(args.teacher_config)
    eligible = set(protocol.pseudo_classes(args.stage))
    predictions = {}
    with tempfile.TemporaryDirectory(prefix='dataset_teacher_') as directory:
        manifest = Path(directory) / 'geometry.pkl'
        with manifest.open('wb') as stream:
            pickle.dump(dict(metainfo={}, data_list=records), stream)
        inference = geometry_dataset(manifest, templates[current]['pipeline'])
        with torch.inference_mode():
            for index, key in enumerate(ids):
                inputs = model.data_preprocessor(pseudo_collate([inference[index]]), training=False)
                result = model(**inputs, mode='predict')[0].pred_instances_3d
                labels = np.asarray(global_ids)[result.labels_3d.cpu().numpy()]
                keep = np.isin(labels, list(eligible))
                boxes = torch.cat((result.bboxes_3d.gravity_center,
                    result.bboxes_3d.tensor[:, 3:]), dim=1).cpu().numpy()
                predictions[key] = dict(boxes=boxes[keep].tolist(), labels=labels[keep].tolist(),
                    scores=result.scores_3d.cpu().numpy()[keep].tolist())
                print(f'teacher {index + 1}/{len(ids)} {key}: {int(keep.sum())} old-only boxes', flush=True)
    for hashes in (annotations, geometry, superpoints, sources):
        verify_hashes(hashes, 'teacher inputs')
    if teacher_hash != sha256(args.checkpoint) or config_hash != sha256(args.teacher_config):
        raise ValueError('teacher checkpoint/config changed during inference')
    payload = dict(version=1, protocol_id=protocol.identity, stage=args.stage,
        teacher_stage=args.stage - 1, teacher_sha256=teacher_hash, teacher_config_sha256=config_hash,
        global_classes=list(protocol.global_classes), eligible_global_ids=sorted(eligible),
        coordinates='native_depth_gravity', policy=dataset_pseudo_policy(args.stage),
        annotations=annotations, geometry=geometry, superpoints=superpoints, sources=sources,
        predictions=predictions)
    if teacher_method == 'tr3d_obj':
        payload['teacher_method'] = teacher_method
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Validate the complete candidate before exclusive publication.
    with tempfile.TemporaryDirectory(dir=args.output.parent) as directory:
        temporary = Path(directory) / 'pseudo.json'
        temporary.write_text(json.dumps(payload, allow_nan=False, indent=2) + '\n')
        load_dataset_pseudo(temporary, protocol, args.stage, teacher_hash)
        import os
        os.link(temporary, args.output)


if __name__ == '__main__':
    main()

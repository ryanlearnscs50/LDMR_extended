#!/usr/bin/env python3
"""Measure sealed native dataset LDMR trajectories; launch detached.

This collector uses actual saved detector weights and original LDMR matching
and Design2 scoring. It does not enable replay training or online reviewing.
"""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import pickle
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


from ldmr_unidet3d.dataset_geometry import validate_geometry_sample


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('config', 'exports-json', 'roots-json', 'upstream-root', 'output'):
        parser.add_argument('--' + name, required=True, type=Path)
    parser.add_argument('--checkpoint', action='append', default=[], help='epoch=path, including actual initialization at epoch0')
    parser.add_argument('--replay-seats', type=Path, help='JSON list of scene_id/save_stage from previous bank')
    parser.add_argument('--diagnostic-scene-limit', type=int)
    parser.add_argument('--seed', type=int, default=200)
    parser.add_argument('--preflight-only', action='store_true',
                        help='check native annotation-free geometry pipelines without detector inference')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('output exists; refusing to overwrite LD evidence')
    from ldmr_unidet3d.collection import checkpoint_schedule, context_digest
    from ldmr_unidet3d.sequence import sha256, verify_hashes
    if args.preflight_only and args.checkpoint:
        parser.error('preflight does not measure checkpoints')
    schedule = [] if args.preflight_only else checkpoint_schedule(args.checkpoint)
    sys.path.insert(0, str(args.upstream_root.resolve()))
    import numpy as np
    import torch
    from mmengine.config import Config
    from mmengine.dataset import pseudo_collate
    from mmengine.registry import init_default_scope
    from mmengine.runner import set_random_seed
    from mmdet3d.registry import DATASETS, MODELS
    from mmdet3d.structures import DepthInstance3DBoxes, Box3DMode
    from ldmr_unidet3d import dataset_host
    from ldmr_unidet3d.dataset_configuration import protocol_from_config
    from ldmr_unidet3d.dataset_protocol import native_dataset_from_path
    from ldmr_unidet3d.dataset_collection import dataset_seat_pool, bind_dataset_geometry
    from ldmr_unidet3d.dataset_learning_dynamics import (
        DatasetLDProtocol, measure_dataset_scene, score_dataset_design2)
    from ldmr_unidet3d.trajectories import make_snapshot, write_snapshot
    from generate_dataset_pseudo import geometry_record, geometry_dataset
    init_default_scope('mmdet3d')
    cfg = Config.fromfile(str(args.config))
    protocol = protocol_from_config(cfg)
    stage = cfg.dataset_incremental.stage
    if cfg.dataset_incremental.protocol_id != protocol.identity:
        raise ValueError('dataset LD config protocol mismatch')
    if schedule and schedule[-1][0] > cfg.train_cfg.max_epochs:
        raise ValueError('measurement schedule exceeds stage schedule')
    native_path = args.upstream_root/'configs/unidet3d_1xb8_scannet_s3dis_multiscan_3rscan_scannetpp_arkitscenes.py'
    metadata = [args.config, args.exports_json, args.roots_json, native_path]
    if args.replay_seats:
        metadata.append(args.replay_seats)
    inputs = {str(p.resolve()): sha256(p) for p in metadata}
    exports = json.loads(args.exports_json.read_text())
    records = []
    for domain in protocol.seen_datasets(stage):
        path = Path(exports[domain]['train'])
        inputs[str(path.resolve())] = sha256(path)
        payload = pickle.loads(path.read_bytes())
        if (payload['protocol_id'] != protocol.identity or payload['split'] != 'train'
                or payload['dataset'] != domain
                or tuple(payload['global_classes']) != protocol.global_classes
                or {d: tuple(v) for d,v in payload['dataset_classes'].items()} != protocol.classes):
            raise ValueError('LD requires matching native training exports')
        inputs.update(payload['annotations_sha256'])
        records.extend(payload['records'])
    requested = json.loads(args.replay_seats.read_text()) if args.replay_seats else []
    seats = dataset_seat_pool(records, protocol, stage, requested, args.diagnostic_scene_limit)
    verify_hashes(inputs, 'native exported annotation sources')
    wanted = {r['scene_id'] for r in seats}
    roots = json.loads(args.roots_json.read_text())
    native = Config.fromfile(str(native_path))
    templates = {native_dataset_from_path(t['data_root']): t
                 for t in native.val_dataloader.dataset.datasets}
    geometry_by_id = {}
    needed = {r['dataset'] for r in seats}
    for original in native.train_dataloader.dataset.datasets:
        domain = native_dataset_from_path(original['data_root'])
        if domain not in needed:
            continue
        item = deepcopy(original)
        item.update(data_root=roots[domain], pipeline=[])
        item.pop('partition', None)
        dataset = DATASETS.build(item)
        ann_path = str(Path(dataset.ann_file).resolve())
        ann_hash = sha256(dataset.ann_file)
        if ann_path not in inputs or inputs[ann_path] != ann_hash:
            raise ValueError('native parser annotation differs from sealed training export')
        for index in range(len(dataset)):
            info = dataset.get_data_info(index)
            sid = protocol.scene_key(domain, Path(info['lidar_path']).name)
            if sid in wanted:
                if sid in geometry_by_id:
                    raise ValueError('duplicate native LD geometry')
                geometry_by_id[sid] = geometry_record(info)
    geometry = bind_dataset_geometry(seats, geometry_by_id)
    for row in geometry:
        for path in (row['lidar_path'], row['super_pts_path']):
            inputs[path] = sha256(path)
    repo = Path(__file__).resolve().parents[2]
    sources = list((repo/'adapters').rglob('*.py')) + list((args.upstream_root/'unidet3d').rglob('*.py'))
    sources += [repo/p for p in ('mmdet3d/core/evaluation/scene_class_stats.py',
        'mmdet3d/utils/learning_dynamics_scoring.py',
        'configs/incremental/scannet/tr3d_dynamic_head_s5_scene_memory_ld_design2_reviewing.py',
        'configs/_base_/class_mappings/scannet_dynamic_head_mappings.py')]
    hashes = {str(p.resolve()): sha256(p) for p in sources}
    checkpoints = {str(p): sha256(p) for _, p in schedule}
    pipelines = {d: templates[d]['pipeline'] for d in needed}
    context = dict(version=1, protocol_id=protocol.identity, stage=stage,
        expected_steps=[s for s, _ in schedule], seed=args.seed, inputs=inputs,
        sources=hashes, inference_pipelines=pipelines, geometry=geometry, seats=seats,
        iou_thr=.25, q_metric='f1', eps=1e-9,
        diagnostic_scene_limit=args.diagnostic_scene_limit,
        runtime=dict(torch=torch.__version__, cuda=torch.version.cuda))
    # Native ScanNet alignment is a NumPy matrix. Canonicalize the sealed
    # context while keeping the parser's original objects in the input pipeline.
    context = json.loads(json.dumps(context, allow_nan=False,
        default=lambda value: value.tolist()))
    digest = context_digest(context)
    def verify():
        verify_hashes(inputs, 'dataset LD inputs')
        verify_hashes(hashes, 'dataset LD sources')
        if not args.preflight_only:
            verify_hashes(checkpoints, 'dataset LD checkpoints')
    verify()
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/'context.json').write_text(json.dumps(context, indent=2, allow_nan=False)+'\n')
    snapshots, artifacts = [], {}
    with tempfile.TemporaryDirectory(prefix='dataset_ld_') as directory:
        datasets = []
        for index, (seat, row) in enumerate(zip(seats, geometry)):
            manifest = Path(directory)/f'geometry_{index}.pkl'
            with manifest.open('wb') as stream:
                pickle.dump(dict(metainfo={}, data_list=[row]), stream)
            datasets.append(geometry_dataset(manifest, pipelines[seat['dataset']]))
        if args.preflight_only:
            checks = []
            for seat, dataset in zip(seats, datasets):
                sample = dataset[0]
                count = validate_geometry_sample(sample)
                checks.append(dict(scene_id=seat['scene_id'], save_stage=seat['save_stage'],
                    points=count, gt_boxes=len(seat['labels'])))
            verify()
            (args.output/'preflight.json').write_text(json.dumps(dict(status='passed',
                scope='Native training export and annotation-free inference geometry only; no detector measurements',
                measurement_context_sha256=digest, seats=checks), indent=2)+'\n')
            return
        set_random_seed(args.seed)
        model = MODELS.build(cfg.model)
        for epoch, path in schedule:
            verify()
            checkpoint = torch.load(path, map_location='cpu')
            dataset_host.validate_dataset_checkpoint(checkpoint, model.state_dict(), protocol.identity, stage)
            meta = checkpoint['meta']
            if (type(meta.get('epoch')) is not int or meta['epoch'] != epoch
                    or (epoch == 0 and stage > 1
                        and meta.get('dataset_initialized_from_stage') != stage - 1)):
                raise ValueError('dataset LD requires actual stage initialization and exact checkpoint epochs')
            model.load_state_dict(checkpoint['state_dict'], strict=True)
            if any(not torch.equal(v.cpu(), checkpoint['state_dict'][k].cpu()) for k,v in model.state_dict().items()):
                raise ValueError('dataset LD model did not load exact checkpoint weights')
            del checkpoint
            model.cuda().eval().requires_grad_(False)
            measured = []
            with torch.inference_mode():
                for index, (seat, dataset) in enumerate(zip(seats, datasets)):
                    set_random_seed(args.seed + index)
                    sample = dataset[0]
                    validate_geometry_sample(sample)
                    batch = model.data_preprocessor(pseudo_collate([sample]), training=False)
                    result = model(**batch, mode='predict')[0].pred_instances_3d
                    ids = np.asarray(protocol.local_to_global[seat['dataset']])
                    prediction = dict(boxes=torch.cat((result.bboxes_3d.gravity_center,
                        result.bboxes_3d.tensor[:, 3:]), dim=1).cpu().numpy(),
                        labels=ids[result.labels_3d.cpu().numpy()], scores=result.scores_3d.cpu().numpy())
                    measured.append(measure_dataset_scene(prediction,
                        np.asarray(seat['boxes'], dtype=np.float32).reshape(-1, len(seat['boxes'][0]) if seat['boxes'] else 6),
                        np.asarray(seat['labels'], dtype=np.int64), protocol=protocol,
                        stage=stage, scene_id=seat['scene_id'], save_stage=seat['save_stage'],
                        box_type_3d=DepthInstance3DBoxes, box_mode_3d=Box3DMode.DEPTH))
                    print(f'epoch{epoch} seat{index+1}/{len(seats)}: {seat["scene_id"]}', flush=True)
            verify()
            snapshot = make_snapshot(measured, protocol=DatasetLDProtocol(protocol), stage=stage,
                step=epoch, checkpoint_sha256=checkpoints[str(path)], measurement_sha256=digest,
                q_metric='f1')
            name = f'snapshot_{epoch}.json'
            artifacts[name] = write_snapshot(args.output/name, snapshot, DatasetLDProtocol(protocol))
            snapshots.append(snapshot)
    scores = score_dataset_design2(snapshots, protocol, context['expected_steps'])
    (args.output/'scores.json').write_text(json.dumps(scores, indent=2, allow_nan=False)+'\n')
    verify()
    artifacts.update({name: sha256(args.output/name) for name in ('context.json','scores.json')})
    report = dict(status='complete', measurement_sha256=digest, artifacts=artifacts,
        checkpoints=checkpoints, steps=context['expected_steps'], seats=len(seats),
        diagnostic_scene_limit=args.diagnostic_scene_limit)
    with (args.output/'complete.json').open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()

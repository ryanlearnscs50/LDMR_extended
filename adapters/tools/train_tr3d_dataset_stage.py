#!/usr/bin/env python3
"""Train one dataset-incremental stage with the original TR3D legacy runner.

Run detached using the legacy interpreter. Native exports must be created with
export_dataset_infos.py in the modern environment first.
"""
import argparse
import json
from pathlib import Path
import pickle
import sys

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO/'adapters'), str(REPO/'configs/_base_/class_mappings')]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exports-json', type=Path, required=True)
    parser.add_argument('--stage', type=int, required=True)
    parser.add_argument('--work-dir', type=Path, required=True)
    parser.add_argument('--previous-checkpoint', type=Path)
    parser.add_argument('--method', choices=['fine_tuning', 'pseudo','ldmr','joint','tr3d_obj'], default='fine_tuning')
    parser.add_argument('--object-bank', type=Path, help='preceding object bank JSON descriptor')
    parser.add_argument('--pseudo-labels', type=Path)
    parser.add_argument('--epochs', type=int, default=12)
    parser.add_argument('--repeats', type=int, default=15)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--seed', type=int, default=200)
    parser.add_argument('--preflight-only', action='store_true')
    parser.add_argument('--zero-gradient-bbox-exp', action='store_true', help='validated local zero-gradient exponential backward repair')
    parser.add_argument('--diagnostic-scene-limit', type=int)
    parser.add_argument('--context',type=Path)
    parser.add_argument('--context-sha256')
    parser.add_argument('--replay-seats',type=Path)
    args = parser.parse_args()
    if args.work_dir.exists():
        parser.error('work directory already exists')
    from mmcv import Config
    from mmcv.utils import import_modules_from_strings
    from mmdet.apis import set_random_seed
    from mmdet3d.apis import train_model
    from mmdet3d.datasets import build_dataset
    from mmdet3d.models import build_model
    from ldmr_unidet3d.dataset_protocol import DatasetIncrementalProtocol
    from ldmr_tr3d.configuration import dataset_stage_config
    from ldmr_tr3d.config_io import write_resolved_config
    exports = json.loads(args.exports_json.read_text())
    with open(next(iter(exports.values()))['train'], 'rb') as stream:
        payload = pickle.load(stream)
    protocol = DatasetIncrementalProtocol(payload['dataset_classes'])
    base = Config.fromfile(str(REPO/'configs/tr3d/tr3d_sunrgbd-3d-40class.py'))
    if args.object_bank and args.method != 'tr3d_obj':
        parser.error('object bank requires the tr3d_obj method')
    if args.method == 'ldmr':
        if args.diagnostic_scene_limit is not None or not all((args.context,args.context_sha256,args.replay_seats)):
            parser.error('TR3D LDMR requires full native context and explicit bank replay seats')
        from ldmr_tr3d.dataset_ldmr_configuration import dataset_ldmr_config
        cfg = Config(dataset_ldmr_config(base.to_dict(),protocol,exports,args.stage,args.work_dir.absolute(),
            args.context,args.context_sha256,json.loads(args.replay_seats.read_text()),
            args.epochs,args.batch_size,args.workers,args.repeats,args.previous_checkpoint,args.pseudo_labels,args.seed))
    else:
        if any((args.context,args.context_sha256,args.replay_seats)):
            parser.error('LD/replay inputs require the LDMR method')
        cfg = Config(dataset_stage_config(base.to_dict(), protocol, exports, args.stage,
            args.work_dir.absolute(), args.epochs, args.batch_size, args.workers,
            args.repeats, args.previous_checkpoint, method=args.method, pseudo_path=args.pseudo_labels,
            object_bank=json.loads(args.object_bank.read_text()) if args.object_bank else None))
    if args.zero_gradient_bbox_exp:
        cfg.model.head.zero_gradient_bbox_exp = True
    if args.diagnostic_scene_limit is not None:
        if args.diagnostic_scene_limit < 1:
            parser.error('diagnostic scene limit must be positive')
        cfg.data.train.dataset.max_scenes = args.diagnostic_scene_limit
        cfg.data.val.max_scenes = args.diagnostic_scene_limit
        cfg.data.test.max_scenes = args.diagnostic_scene_limit
        cfg.dataset_incremental.diagnostic_scene_limit = args.diagnostic_scene_limit
        cfg.checkpoint_config.meta.dataset_incremental_diagnostic_scene_limit = args.diagnostic_scene_limit
    import_modules_from_strings(**cfg.custom_imports)
    cfg.gpu_ids = [0]
    cfg.seed = args.seed
    set_random_seed(args.seed)
    datasets = [build_dataset(cfg.data.train)]
    sample = datasets[0][0]
    model = build_model(cfg.model)
    if args.method == 'ldmr':
        context = json.loads(args.context.read_text())
        actual = {(r['sample_idx'],r['replay_from_stage']):r['lidar_path'] for r in datasets[0].dataset.ldmr_records}
        expected = {(s['scene_id'],s['save_stage']):s['lidar_path'] for s in context['seats']}
        if actual != expected:raise ValueError('TR3D trainer differs from sealed full native LD pool')
        validation = build_dataset(cfg.data.val)
        train_paths = set(actual.values())
        if any(r['lidar_points']['lidar_path'] in train_paths for r in validation.data_infos):
            raise ValueError('TR3D LDMR train/validation overlap')
        del validation
        if args.preflight_only:
            for index in range(len(datasets[0].dataset)):
                datasets[0].dataset[index]
    if args.preflight_only:
        print(f'TR3D native dataset increment built: {len(datasets[0])} repeated scenes, {len(protocol.global_classes)} global classes')
        return
    args.work_dir.mkdir(parents=True, exist_ok=False)
    write_resolved_config(cfg,args.work_dir/'resolved_stage.py')
    if args.method == 'ldmr':
        from ldmr_unidet3d.sequence import sha256
        (args.work_dir/'provenance.json').write_text(json.dumps(dict(arguments=vars(args),
            context_sha256=args.context_sha256,replay_sha256=sha256(args.replay_seats)),default=str,indent=2)+'\n')
    model.CLASSES = tuple(protocol.global_classes)
    train_model(model, datasets, cfg, distributed=False, validate=True,
                meta=dict(dataset_incremental_protocol_id=protocol.identity,
                          dataset_incremental_stage=args.stage))
    if args.method in ('ldmr', 'joint'):
        import subprocess
        subprocess.run([sys.executable,str(REPO/'adapters/tools/evaluate_tr3d_dataset_stage.py'),
            '--config',str(args.work_dir/'resolved_stage.py'),
            '--checkpoint',str(args.work_dir/f'epoch_{args.epochs}.pth'),
            '--output',str(args.work_dir/'final_metrics.json')],check=True)


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Train one native dataset increment with fine-tuning; use a detached launcher.

Roots JSON maps all six native dataset names to prepared directories. Paths
must include exactly one native dataset name, as required by upstream routing.
Pseudo labeling reuses the LDMR filters with native UniDet3D box/distance loss.
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--upstream-root', type=Path, required=True)
    parser.add_argument('--roots-json', type=Path, required=True)
    parser.add_argument('--work-dir', type=Path, required=True)
    parser.add_argument('--stage', type=int, required=True)
    parser.add_argument('--previous-checkpoint', type=Path)
    parser.add_argument('--method', choices=['fine_tuning', 'pseudo', 'tr3d_obj', 'joint'], default='fine_tuning')
    parser.add_argument('--target-mode', choices=['native', 'boxes'], default='native')
    parser.add_argument('--object-bank', type=Path, help='preceding object-bank descriptor JSON')
    parser.add_argument('--pseudo-labels', type=Path)
    parser.add_argument('--diagnostic-scene-limit', type=int,
                        help='limit each annotation file for execution checks; never a benchmark result')
    parser.add_argument('--epochs', type=int, default=180)
    parser.add_argument('--validation-interval', type=int, default=15)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--seed', type=int, default=200)
    parser.add_argument('--preflight-only', action='store_true')
    parser.add_argument('--save-ld-initialization', action='store_true',
                        help='save actual epoch-zero detector for standalone LD measurements')
    args = parser.parse_args()
    if args.work_dir.exists():
        parser.error('work directory exists; refusing to overwrite')
    sys.path.insert(0, str(args.upstream_root.absolute()))
    from mmengine.config import Config
    from mmengine.registry import init_default_scope
    from mmengine.runner import Runner, set_random_seed
    from mmdet3d.registry import MODELS, DATASETS
    import torch
    from ldmr_unidet3d import dataset_host
    from ldmr_unidet3d.dataset_configuration import dataset_stage_config
    from ldmr_unidet3d.metrics import json_metrics
    from ldmr_unidet3d.sequence import sha256
    base = Config.fromfile(str(args.upstream_root /
        'configs/unidet3d_1xb8_scannet_s3dis_multiscan_3rscan_scannetpp_arkitscenes.py'))
    roots = json.loads(args.roots_json.read_text())
    cfg = Config(dataset_stage_config(base.to_dict(), args.stage, roots,
        args.work_dir.absolute(), args.epochs, args.batch_size, args.workers,
        args.validation_interval, args.previous_checkpoint.absolute() if args.previous_checkpoint else None,
        method=args.method, target_mode=args.target_mode, pseudo_path=args.pseudo_labels,
        object_bank=json.loads(args.object_bank.read_text()) if args.object_bank else None))
    cfg.randomness = dict(seed=args.seed)
    if args.save_ld_initialization:
        cfg.custom_hooks.append(dict(type='DatasetLDInitializationHook',
            protocol_id=cfg.dataset_incremental.protocol_id, stage=args.stage,
            checkpoint_path=cfg.load_from))
    if args.diagnostic_scene_limit is not None:
        if args.diagnostic_scene_limit < 1:
            parser.error('diagnostic scene limit must be positive')
        cfg.dataset_incremental.diagnostic_scene_limit = args.diagnostic_scene_limit
        for split in ('train', 'val', 'test'):
            for item in cfg[split + '_dataloader'].dataset.datasets:
                item['indices'] = args.diagnostic_scene_limit
    init_default_scope('mmdet3d')
    set_random_seed(args.seed)
    # Dataset construction validates every metadata schema; check an actual
    # batch before creating a long-running training output directory.
    sizes = {}
    train_files = set()
    for split in ('train', 'val'):
        dataset = DATASETS.build(cfg[split + '_dataloader'].dataset)
        sizes[split] = len(dataset)
        files = set()
        for child in dataset.datasets:
            for i in range(len(child)):
                info = child.get_data_info(i)
                point = Path(info['lidar_points']['lidar_path'])
                if not point.is_file():
                    raise FileNotFoundError(point)
                files.add(str(point.resolve()))
            child[0]
        if split == 'train':
            train_files = files
        elif train_files & files:
            raise ValueError('train/validation point-file overlap')
    model = MODELS.build(cfg.model)
    if args.previous_checkpoint:
        dataset_host.validate_dataset_checkpoint(torch.load(args.previous_checkpoint, map_location='cpu'),
            model.state_dict(), cfg.dataset_incremental.protocol_id, args.stage - 1,
            'tr3d_obj' if args.method == 'tr3d_obj' else None)
    del model
    if args.preflight_only:
        print(json.dumps(dict(status='preflight_passed', sizes=sizes,
            protocol=dict(cfg.dataset_incremental))))
        return
    args.work_dir.mkdir(parents=True, exist_ok=False)
    cfg.dump(str(args.work_dir / 'resolved_stage.py'))
    (args.work_dir / 'provenance.json').write_text(json.dumps(dict(
        arguments=vars(args), sizes=sizes, roots_sha256=sha256(args.roots_json),
        previous_checkpoint_sha256=sha256(args.previous_checkpoint) if args.previous_checkpoint else None,
        protocol=dict(cfg.dataset_incremental)), default=str, indent=2) + '\n')
    runner = Runner.from_cfg(cfg)
    runner.train()
    metrics, undefined = json_metrics(runner.val())
    (args.work_dir / 'final_metrics.json').write_text(json.dumps(dict(
        metrics=metrics, undefined_metrics=undefined, stage=args.stage,
        protocol=dict(cfg.dataset_incremental)), indent=2) + '\n')


if __name__ == '__main__':
    main()

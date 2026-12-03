#!/usr/bin/env python3
"""Experimental native LDMR replay stage; launch detached for GPU training.

Uses the original continuous Runner/optimizer, native data transforms,
sealed annotation-free observations and the original review weights/sampler.
Stage-end bank publication is a separate legacy-runtime update_dataset_bank.py.
"""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('upstream-root','roots-json','context','replay-seats','work-dir'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--context-sha256',required=True)
    parser.add_argument('--stage',type=int,required=True)
    parser.add_argument('--previous-checkpoint',type=Path)
    parser.add_argument('--pseudo-labels',type=Path)
    parser.add_argument('--epochs',type=int,default=180)
    parser.add_argument('--batch-size',type=int,default=8)
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--validation-interval',type=int)
    parser.add_argument('--seed',type=int,default=200)
    parser.add_argument('--diagnostic',action='store_true')
    parser.add_argument('--preflight-only',action='store_true')
    args=parser.parse_args()
    if args.work_dir.exists():
        parser.error('work directory exists; refusing to overwrite')
    sys.path.insert(0,str(args.upstream_root.resolve()))
    import torch
    from mmengine.config import Config
    from mmengine.registry import init_default_scope
    from mmengine.runner import Runner,set_random_seed
    from mmdet3d.registry import MODELS,DATASETS
    from ldmr_unidet3d import dataset_host
    from ldmr_unidet3d.dataset_ldmr_configuration import dataset_ldmr_stage_config
    from ldmr_unidet3d.metrics import json_metrics
    from ldmr_unidet3d.sequence import sha256
    base=Config.fromfile(str(args.upstream_root/'configs/unidet3d_1xb8_scannet_s3dis_multiscan_3rscan_scannetpp_arkitscenes.py')).to_dict()
    context=json.loads(args.context.read_text())
    diagnostic = context.get('diagnostic_scene_limit') is not None
    if diagnostic != args.diagnostic:
        parser.error('diagnostic flag must match the sealed context; full runs require the complete pool')
    interval = args.validation_interval or (1 if diagnostic else 15)
    roots=json.loads(args.roots_json.read_text())
    replay=json.loads(args.replay_seats.read_text())
    cfg=Config(dataset_ldmr_stage_config(base,args.stage,roots,args.work_dir.resolve(),args.epochs,
        context_path=args.context.resolve(),context_sha256=args.context_sha256,replay_seats=replay,
        previous_checkpoint=args.previous_checkpoint.resolve() if args.previous_checkpoint else None,
        pseudo_path=args.pseudo_labels.resolve() if args.pseudo_labels else None,
        batch_size=args.batch_size,workers=args.workers,validation_interval=interval,
        seed=args.seed,allow_diagnostic=diagnostic))
    if diagnostic:
        for split in ('val','test'):
            for item in cfg[split+'_dataloader'].dataset.datasets:
                item['indices']=context['diagnostic_scene_limit']
    init_default_scope('mmdet3d')
    set_random_seed(args.seed)
    train=DATASETS.build(cfg.train_dataloader.dataset)
    validation=DATASETS.build(cfg.val_dataloader.dataset)
    current={(r['sample_idx'],r['replay_from_stage']):r['lidar_path'] for r in train.ldmr_records}
    measured={(s['scene_id'],s['save_stage']):s['lidar_path'] for s in context['seats']}
    if current!=measured:
        raise ValueError('native replay data differs from LD measurement plan')
    files={str(Path(r['lidar_path']).resolve()) for r in train.ldmr_records}
    for child in validation.datasets:
        for index in range(len(child)):
            path=Path(child.get_data_info(index)['lidar_points']['lidar_path']).resolve()
            if str(path) in files:
                raise ValueError('native replay training/validation point overlap')
    # Exercise every diagnostic training seat, including current pseudo merging
    # and saved-domain geometry, before detector construction/training.
    samples=[]
    for index,row in enumerate(train.ldmr_records):
        sample=train[index]
        samples.append(dict(scene=row['sample_idx'],replay=row['is_replay'],
            points=len(sample['inputs']['points']),
            boxes=len(sample['data_samples'].gt_instances_3d.labels_3d)))
    model=MODELS.build(cfg.model)
    if args.previous_checkpoint:
        dataset_host.validate_dataset_checkpoint(torch.load(args.previous_checkpoint,map_location='cpu'),
            model.state_dict(),cfg.dataset_incremental.protocol_id,args.stage-1)
    del model
    report=dict(status='preflight_passed',scope='Native replay pipelines and model schema; no CNN training',
        diagnostic_scene_limit=context.get('diagnostic_scene_limit'),
        train=len(train),validation=len(validation),samples=samples,
        context_sha256=args.context_sha256,protocol=cfg.dataset_incremental.to_dict())
    if args.preflight_only:
        print(json.dumps(report,indent=2))
        return
    args.work_dir.mkdir(parents=True,exist_ok=False)
    cfg.dump(str(args.work_dir/'resolved_stage.py'))
    (args.work_dir/'provenance.json').write_text(json.dumps(dict(arguments=vars(args),
        roots_sha256=sha256(args.roots_json),replay_sha256=sha256(args.replay_seats),
        previous_checkpoint_sha256=sha256(args.previous_checkpoint) if args.previous_checkpoint else None,
        pseudo_sha256=sha256(args.pseudo_labels) if args.pseudo_labels else None,
        preflight=report),default=str,indent=2)+'\n')
    # Release preflight datasets before constructing the native Runner copies.
    del train,validation
    runner=Runner.from_cfg(cfg)
    runner.train()
    metrics,undefined=json_metrics(runner.val())
    (args.work_dir/'final_metrics.json').write_text(json.dumps(dict(scope='diagnostic' if diagnostic else 'full_training',
        metrics=metrics,undefined_metrics=undefined,protocol=cfg.dataset_incremental.to_dict()),indent=2)+'\n')


if __name__=='__main__':
    main()

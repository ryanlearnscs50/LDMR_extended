#!/usr/bin/env python3
"""Native per-dataset final evaluation using the original TR3D testing API."""
import argparse
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO/'adapters')]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('evaluation output already exists')
    import torch
    from mmcv import Config
    from mmcv.parallel import MMDataParallel
    from mmcv.runner import load_checkpoint
    from mmcv.utils import import_modules_from_strings
    from mmdet3d.apis import single_gpu_test
    from mmdet3d.datasets import build_dataset, build_dataloader
    from mmdet3d.models import build_model
    from ldmr_unidet3d.sequence import sha256
    from ldmr_unidet3d.metrics import json_metrics
    cfg = Config.fromfile(str(args.config))
    import_modules_from_strings(**cfg.custom_imports)
    model = build_model(cfg.model)
    checkpoint = load_checkpoint(model, str(args.checkpoint), map_location='cpu', strict=True)
    context = dict(cfg.dataset_incremental)
    meta = checkpoint.get('meta', {})
    from ldmr_tr3d.configuration import validate_checkpoint_method
    validate_checkpoint_method(meta, context['method'])
    if (meta.get('dataset_incremental_protocol_id') != context['protocol_id']
            or meta.get('dataset_incremental_stage') != context['stage']):
        raise ValueError('TR3D evaluation checkpoint protocol/stage differs')
    if any(not torch.isfinite(v).all() or not torch.equal(v.cpu(),checkpoint['state_dict'][k].cpu()) for k,v in model.state_dict().items()):
        raise ValueError('TR3D evaluation weights did not load exactly')
    dataset = build_dataset(cfg.data.test)
    loader = build_dataloader(dataset, samples_per_gpu=1, workers_per_gpu=0,
                              dist=False, shuffle=False)
    model = MMDataParallel(model.cuda(), device_ids=[0])
    results = single_gpu_test(model, loader)
    metrics = dataset.evaluate(results)
    metrics, undefined = json_metrics(metrics)
    payload = dict(metrics=metrics, protocol=context, scenes=len(dataset),
        scope='diagnostic' if context.get('diagnostic_scene_limit') is not None else 'full_training',
        undefined_metrics=undefined,
        checkpoint_sha256=sha256(args.checkpoint), config_sha256=sha256(args.config),
        annotation_sha256={path: sha256(path) for path in dataset.ann_files})
    with args.output.open('x') as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()

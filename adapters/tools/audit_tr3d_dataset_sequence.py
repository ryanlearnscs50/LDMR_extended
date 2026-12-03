#!/usr/bin/env python3
"""Check six TR3D checkpoints and actual stage-transfer receipts on CPU."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--epochs', type=int, required=True)
    parser.add_argument('--diagnostic', action='store_true')
    parser.add_argument('--method', choices=['fine_tuning','pseudo','tr3d_obj'])
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('output exists')
    import torch
    import math
    from ldmr_unidet3d.dataset_protocol import DATASET_ORDER
    from ldmr_unidet3d.sequence import sha256
    def finite(value):
        if isinstance(value, torch.Tensor):
            if not torch.isfinite(value).all():
                raise ValueError('nonfinite saved TR3D tensor')
        elif isinstance(value, dict):
            for child in value.values():
                finite(child)
        elif isinstance(value, (list, tuple)):
            for child in value:
                finite(child)
        elif isinstance(value,float) and not math.isfinite(value):
            raise ValueError('nonfinite saved TR3D optimizer scalar')
    protocol_id = None
    stages = []
    previous = None
    for stage, dataset in enumerate(DATASET_ORDER, 1):
        directory = args.run/f'stage_{stage}_{dataset}'
        path = directory/f'epoch_{args.epochs}.pth'
        checkpoint = torch.load(path, map_location='cpu')
        meta = checkpoint['meta']
        protocol_id = protocol_id or meta.get('dataset_incremental_protocol_id')
        if (not protocol_id or meta.get('dataset_incremental_protocol_id') != protocol_id
                or meta.get('dataset_incremental_stage') != stage or meta.get('epoch') != args.epochs
                or bool(meta.get('dataset_incremental_diagnostic_scene_limit')) != args.diagnostic
                or (args.method is not None and meta.get('dataset_incremental_method') != args.method)
                or not checkpoint.get('state_dict') or not checkpoint.get('optimizer')):
            raise ValueError('TR3D checkpoint stage/epoch/diagnostic contract mismatch')
        finite(checkpoint['state_dict'])
        finite(checkpoint['optimizer'])
        if previous:
            receipt = json.loads((directory/'loaded_initialization.json').read_text())
            if (receipt.get('loaded_state_exact') is not True or receipt['stage'] != stage
                    or receipt['protocol_id'] != protocol_id or receipt['checkpoint_sha256'] != sha256(previous)):
                raise ValueError('TR3D actual loaded transfer receipt mismatch')
        stages.append(dict(stage=stage, dataset=dataset, checkpoint_sha256=sha256(path)))
        previous = path
    report = dict(status='passed', diagnostic=args.diagnostic, method=args.method, stages=stages,
                  scope='Six finite TR3D model/optimizer checkpoints and five exact runtime transfers; no accuracy claim')
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2)
        stream.write('\n')


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Audit one native LDMR stage; keep diagnostic and full-run evidence separate."""
import argparse
import json
import math
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--diagnostic',action='store_true')
    parser.add_argument('--context-recovery',type=Path)
    parser.add_argument('--context-recovery-sha256')
    args=parser.parse_args()
    if args.output.exists():parser.error('output exists')
    import torch
    from ldmr_unidet3d.dataset_protocol import DatasetIncrementalProtocol
    from ldmr_unidet3d.dataset_collection import load_dataset_collection
    from ldmr_unidet3d.sequence import sha256
    context=json.loads((args.run/'dataset_ld/context.json').read_text())
    if (context.get('diagnostic_scene_limit') is not None) != args.diagnostic:
        raise ValueError('stage audit diagnostic scope differs from requested run')
    protocol=DatasetIncrementalProtocol(context['dataset_classes'])
    stage=context['stage'];epoch=context['expected_steps'][-1]
    accepted=load_dataset_collection(args.run/'dataset_ld',protocol,stage,
        expected_steps=context['expected_steps'],
        expected_complete_sha256=sha256(args.run/'dataset_ld/complete.json'),allow_diagnostic=args.diagnostic,
        context_recovery=args.context_recovery,context_recovery_sha256=args.context_recovery_sha256)
    checkpoint=torch.load(args.run/f'epoch_{epoch}.pth',map_location='cpu')
    def finite(value):
        if isinstance(value,torch.Tensor):
            if not torch.isfinite(value).all():raise ValueError('nonfinite detector/optimizer state')
        elif isinstance(value,dict):
            for v in value.values():finite(v)
        elif isinstance(value,(list,tuple)):
            for v in value:finite(v)
        elif isinstance(value,float) and not math.isfinite(value):
            raise ValueError('nonfinite optimizer scalar')
    if not checkpoint.get('optimizer') or not checkpoint.get('state_dict'):
        raise ValueError('native final checkpoint lacks optimizer or detector state')
    finite(checkpoint['state_dict']);finite(checkpoint['optimizer'])
    meta=checkpoint['meta']
    if (meta['dataset_incremental_protocol_id']!=protocol.identity
            or meta['dataset_incremental_stage']!=stage or meta['epoch']!=epoch):
        raise ValueError('native final checkpoint stage/protocol mismatch')
    observation=torch.load(args.run/'dataset_ld'/f'epoch_{epoch}.pth',map_location='cpu')
    if (set(checkpoint['state_dict']) != set(observation['state_dict'])
            or any(not torch.equal(v,observation['state_dict'][k]) for k,v in checkpoint['state_dict'].items())):
        raise ValueError('final online LD checkpoint differs from actual final trained detector')
    if stage>1:
        receipt=json.loads((args.run/'loaded_initialization.json').read_text())
        zero=torch.load(args.run/'dataset_ld/epoch_0.pth',map_location='cpu')
        previous=context['training_config']['load_from']
        prior=torch.load(previous,map_location='cpu')
        if (receipt['loaded_state_exact'] is not True or receipt['checkpoint_sha256']!=sha256(previous)
                or zero['meta']['dataset_initialized_from_stage']!=stage-1
                or any(not torch.equal(v,prior['state_dict'][k]) for k,v in zero['state_dict'].items())):
            raise ValueError('online initialization differs from preceding trained detector')
    report=dict(status='passed',stage=stage,context_recovery=accepted['context_recovery'],
        diagnostic_scene_limit=context.get('diagnostic_scene_limit'),
        scope='Native detector/optimizer, online measurements, original review receipts and actual loaded transfer; benchmark admission is separate',
        steps=context['expected_steps'],seats=len(context['seats']),
        checkpoint_sha256=sha256(args.run/f'epoch_{epoch}.pth'),
        collection_complete_sha256=sha256(args.run/'dataset_ld/complete.json'))
    with args.output.open('x') as stream:
        json.dump(report,stream,indent=2);stream.write('\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()

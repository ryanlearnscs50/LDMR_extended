#!/usr/bin/env python3
"""Write a native seed config for sealed LDMR context preparation; no training."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('upstream-root', 'roots-json', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--stage', type=int, required=True)
    parser.add_argument('--epochs', type=int, required=True)
    parser.add_argument('--previous-checkpoint', type=Path)
    parser.add_argument('--pseudo-labels', type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('seed config exists; refusing to overwrite')
    sys.path.insert(0, str(args.upstream_root.resolve()))
    from mmengine.config import Config
    from ldmr_unidet3d.dataset_configuration import dataset_stage_config
    base = Config.fromfile(str(args.upstream_root / 'configs/'
        'unidet3d_1xb8_scannet_s3dis_multiscan_3rscan_scannetpp_arkitscenes.py'))
    cfg = dataset_stage_config(base.to_dict(), args.stage,
        json.loads(args.roots_json.read_text()), args.output.parent / 'context_only',
        args.epochs, workers=0, previous_checkpoint=args.previous_checkpoint,
        method='pseudo', target_mode='boxes', pseudo_path=args.pseudo_labels)
    Config(cfg).dump(str(args.output))


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Prepare an original TR3D config for full native LD context construction."""
import argparse
import json
from pathlib import Path
import pickle
import sys

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO),str(REPO/'adapters'),str(REPO/'configs/_base_/class_mappings')]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('exports-json','output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--stage',type=int,required=True)
    p.add_argument('--epochs',type=int,default=12)
    p.add_argument('--repeats',type=int,default=15)
    p.add_argument('--batch-size',type=int,default=4)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--previous-checkpoint',type=Path)
    p.add_argument('--pseudo-labels',type=Path)
    args = p.parse_args()
    if args.output.exists():p.error('seed config exists')
    from mmcv import Config
    from ldmr_unidet3d.dataset_protocol import DatasetIncrementalProtocol
    from ldmr_tr3d.configuration import dataset_stage_config
    from ldmr_tr3d.config_io import write_resolved_config
    exports = json.loads(args.exports_json.read_text())
    payload = pickle.loads(Path(exports['scannet']['train']).read_bytes())
    protocol = DatasetIncrementalProtocol(payload['dataset_classes'])
    base = Config.fromfile(str(REPO/'configs/tr3d/tr3d_sunrgbd-3d-40class.py'))
    cfg = Config(dataset_stage_config(base.to_dict(),protocol,exports,args.stage,
        args.output.parent/'context_only',args.epochs,args.batch_size,args.workers,args.repeats,
        args.previous_checkpoint,method='pseudo',pseudo_path=args.pseudo_labels))
    write_resolved_config(cfg,args.output)


if __name__ == '__main__':main()

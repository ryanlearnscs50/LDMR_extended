"""Generate the per-stage training configs of one run.

CLI:
  python -m incremental.gen_configs --run ft_seed0 --seed 0 \
      --epochs eopt --val-interval 32

Writes incremental/configs/<run>/stage<k>_<dataset>.py for k = 1..6. These
files are generated: never hand-edit them, regenerate instead.
"""
import argparse
import copy
import os
import os.path as osp

from .config_builders import (REPO, build_stage_train_cfg, dataset_registry,
                              load_joint_cfg)
from .eopt import resolve_epochs, sched_label
from .manifest import get_manifest

CONFIG_ROOT = osp.join(REPO, 'incremental', 'configs')


def gen_stages(method, run, seed, epochs, val_interval,
               label_visibility='all_current', data_fraction=1.0,
               model_type='UniDet3DIncremental'):
    """`epochs` may be an int (fixed horizon for every stage) or the
    string 'eopt' (per-stage horizons from incremental/eopt_schedule.json)."""
    m = get_manifest()
    out_dir = osp.join(CONFIG_ROOT, run)
    os.makedirs(out_dir, exist_ok=True)
    base = load_joint_cfg()
    reg = dataset_registry(base)  # read-only in the builders
    paths = []
    for stage in range(1, len(m.stage_order) + 1):
        name = m.dataset_at(stage)
        cfg = build_stage_train_cfg(
            stage, method, seed, resolve_epochs(epochs, stage), val_interval,
            label_visibility=label_visibility, data_fraction=data_fraction,
            sched=sched_label(epochs), cfg=copy.deepcopy(base), reg=reg,
            model_type=model_type)
        path = osp.join(out_dir, f'stage{stage}_{name}.py')
        cfg.dump(path)
        paths.append(path)
        print(f'wrote {path}')
    return paths


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--method', default='finetune')
    p.add_argument('--run', required=True)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--epochs', default='eopt',
                   help="int or 'eopt' (per-stage schedule)")
    p.add_argument('--val-interval', type=int, default=32)
    p.add_argument('--data-fraction', type=float, default=1.0,
                   help='shrink train data (dry runs)')
    p.add_argument('--model-type', default='UniDet3DIncremental',
                   help='registry name of the detector (a new method)')
    args = p.parse_args()
    gen_stages(args.method, args.run, args.seed, args.epochs,
               args.val_interval, data_fraction=args.data_fraction,
               model_type=args.model_type)


if __name__ == '__main__':
    main()


"""Checkpoint head expansion for stage transitions.

The classification head's last linear (decoder.outs_cls.2) has one row per
unified class (sorted alphabetically) plus a trailing no_obj row. Growing
C_{k-1} -> C_k re-sorts the unified list, so rows are copied BY CLASS NAME;
rows for new classes come from a freshly initialised nn.Linear of the target
shape (framework-default init). All other weights are copied verbatim;
optimizer/scheduler state is dropped (fresh optimizer per stage).

The fresh rows are drawn with seed 0 for every run seed (`seed` is not
threaded from the run); this matches the reference runs.

CLI:
  python -m incremental.head_surgery --src ck.pth --src-stage 1 \
      --dst-stage 2 --out expanded.pth [--seed 0]
"""
import argparse
from collections import OrderedDict

import torch
import torch.nn as nn

from .manifest import get_manifest

HEAD_W = 'decoder.outs_cls.2.weight'
HEAD_B = 'decoder.outs_cls.2.bias'


def expand_state_dict(state_dict, old_classes, new_classes, seed=0):
    """Return (new_state_dict, info). Class lists exclude no_obj."""
    old_rows = list(old_classes) + ['no_obj']
    new_rows = list(new_classes) + ['no_obj']
    w = state_dict[HEAD_W]
    b = state_dict[HEAD_B]
    assert w.shape[0] == len(old_rows), \
        f'head rows {w.shape[0]} != |C_old|+1 = {len(old_rows)}'
    d_model = w.shape[1]

    with torch.random.fork_rng():
        torch.manual_seed(seed)
        template = nn.Linear(d_model, len(new_rows))
    new_w = template.weight.data.to(w.dtype).clone()
    new_b = template.bias.data.to(b.dtype).clone()

    old_index = {name: i for i, name in enumerate(old_rows)}
    copied, fresh = [], []
    for i, name in enumerate(new_rows):
        j = old_index.get(name)
        if j is not None:
            new_w[i] = w[j]
            new_b[i] = b[j]
            copied.append(name)
        else:
            fresh.append(name)
    assert copied, 'no rows copied — wrong stage pair?'
    assert 'no_obj' in copied

    new_sd = OrderedDict(state_dict.items())
    # keep _metadata: spconv's load hook reads it to detect the weight
    # layout; dropping it makes spconv transpose weights as legacy format and
    # the backbone then loads wrong (mAP collapses to ~0.0004)
    if hasattr(state_dict, '_metadata'):
        new_sd._metadata = state_dict._metadata
    new_sd[HEAD_W] = new_w
    new_sd[HEAD_B] = new_b
    info = dict(n_copied=len(copied), n_fresh=len(fresh),
                fresh_classes=fresh, row_init='random')
    return new_sd, info


def expand_checkpoint(src_path, src_stage, dst_stage, out_path, seed=0,
                      manifest_path=None):
    m = get_manifest(manifest_path) if manifest_path else get_manifest()
    ckpt = torch.load(src_path, map_location='cpu')
    sd = ckpt['state_dict'] if 'state_dict' in ckpt else ckpt
    new_sd, info = expand_state_dict(
        sd, m.revealed(src_stage), m.revealed(dst_stage), seed=seed)
    out = {
        'state_dict': new_sd,
        'meta': {
            **(ckpt.get('meta') or {}),
            'head_surgery': dict(src=str(src_path), src_stage=src_stage,
                                 dst_stage=dst_stage, seed=seed, **info),
        },
    }
    torch.save(out, out_path)
    return info


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--src', required=True)
    p.add_argument('--src-stage', type=int, required=True)
    p.add_argument('--dst-stage', type=int, required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--seed', type=int, default=0)
    args = p.parse_args()
    info = expand_checkpoint(args.src, args.src_stage, args.dst_stage,
                             args.out, seed=args.seed)
    print(f"wrote {args.out}: copied {info['n_copied']} rows, "
          f"fresh {info['n_fresh']}: {info['fresh_classes'][:8]}"
          f"{'...' if info['n_fresh'] > 8 else ''}")


if __name__ == '__main__':
    main()


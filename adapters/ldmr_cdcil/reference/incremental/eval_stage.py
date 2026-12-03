"""Stage-aware evaluation driver.

Given a checkpoint and a stage index, evaluates on the val sets of datasets
1..k and writes machine-readable results.

Two readouts:

* per-stage monitoring (default, `oracle`): each dataset scored with its own
  canonical class list, the exact upstream joint-eval path; with `--all6`,
  datasets not yet trained are also scored on the classes already revealed.
  Written to incremental/results/{run}/stage_{k}.json.
* the reported number (`--task-id-mode unified --geometry uniform --pooled`):
  one shared vocabulary sorted(C_k) for every scene, one pooled indoor_eval
  over all seen datasets' val scenes. Written to
  incremental/results/{run}_p3b/stage_{k}.json; the headline is
  result['pooled']['pooled/mAP_0.25'] at stage 6.

CLI:
  python -m incremental.eval_stage --run ft_seed0 --stage 3 \
      --ckpt work_dirs/incremental/ft_seed0/stage3/epoch_160.pth \
      [--all6] [--passes 2]
  python -m incremental.eval_stage --run ft_seed0 --stage 6 --ckpt ... \
      --task-id-mode unified --geometry uniform --pooled --passes 2
"""
import argparse
import copy
import datetime
import json
import math
import os
import os.path as osp

from .manifest import MANIFEST_PATH, get_manifest

REPO = osp.dirname(osp.dirname(osp.abspath(__file__)))
RESULTS_ROOT = osp.join(REPO, 'incremental', 'results')


def _nest(flat_or_nested, datasets):
    """Normalize metric output to {dataset: {metric: value}}."""
    out = {d: {} for d in datasets}
    for k, v in flat_or_nested.items():
        if isinstance(v, dict):  # IndoorMetric_ nested style
            if k in out:
                out[k].update(v)
        elif '/' in k:  # flattened style
            d, sub = k.split('/', 1)
            if d in out:
                out[d][sub] = v
    return out


def run_eval(cfg, ckpt, work_dir, passes, stage=None):
    """Run `passes` test passes of `cfg` from a single checkpoint.

    A row is evaluated by loading EXACTLY ONE checkpoint;
    `assert_single_snapshot` refuses a config whose model holds several
    snapshots, or a checkpoint that contains a second model (e.g. a frozen
    teacher saved inside a distillation checkpoint: strip it first). Set
    INCREMENTAL_ANALYSIS_ONLY=1 for a deliberate analysis row; the waiver is
    stamped into the result.
    """
    from mmengine.runner import Runner
    from .eval_guard import assert_single_snapshot
    waiver = assert_single_snapshot(cfg, ckpt, stage=stage)
    cfg = copy.deepcopy(cfg)
    cfg.load_from = ckpt
    cfg.work_dir = work_dir
    runner = Runner.from_cfg(cfg)
    run_eval.last_waiver = waiver
    per_pass = []
    for _ in range(passes):
        per_pass.append(runner.test())
    return per_pass


def summarize(per_pass, datasets):
    nested = [_nest(p, datasets) for p in per_pass]
    mean = {}
    for d in datasets:
        mean[d] = {}
        for key in ('mAP_0.25', 'mAP_0.50', 'mAR_0.25', 'mAR_0.50'):
            vals = [n[d][key] for n in nested if key in n[d]]
            if vals:
                mean[d][key] = sum(vals) / len(vals)
    return nested, mean


# --- pooled block ---------------------------------------------------------
# `_nest` drops every `pooled/*` key (d='pooled' is not a dataset name), and
# `summarize` iterates only over dataset names, so `result['mean']` keeps
# exactly the dataset keys. Pooled results are emitted as `result['pooled']`,
# a sibling of `result['mean']`, and the raw per-pass blocks are kept so any
# other weighting stays recomputable offline.

_POOLED_INVARIANT = ('n_classes_total', 'n_classes_scored', 'n_gt_boxes',
                     'n_scenes')


def _denan(obj):
    """Recursively replace NaN/Inf floats with None so the result is valid
    strict JSON. Applied to pooled results only — see the note at json.dump."""
    if isinstance(obj, dict):
        return {k: _denan(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_denan(v) for v in obj]
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    return obj


def extract_pooled(per_pass):
    """Pull `pooled*/...` out of each raw pass dict and average over passes.

    Returns (mean_block, raw_blocks). Scalars are averaged; the counts in
    _POOLED_INVARIANT must agree across passes (they are properties of the
    val set, not of the model) and are kept as ints. `per_class` AP/recall
    are averaged entry-wise, skipping the None (zero-GT) rows.
    """
    raw_blocks = []
    for p in per_pass:
        raw_blocks.append({k: v for k, v in p.items()
                           if k.split('/', 1)[0].startswith('pooled')})
    if not any(raw_blocks):
        return {}, raw_blocks

    keys = [k for k in raw_blocks[0] if not k.endswith('/per_class')]
    mean = {}
    for k in keys:
        vals = [b[k] for b in raw_blocks if k in b and b[k] is not None]
        if not vals or not isinstance(vals[0], (int, float)):
            continue
        short = k.split('/', 1)[1]
        if short in _POOLED_INVARIANT:
            assert len(set(vals)) == 1, \
                f'{k} differs across passes ({sorted(set(vals))}) — the val ' \
                f'set is not a function of the model; this is a defect'
            mean[k] = int(vals[0])
        else:
            mean[k] = sum(vals) / len(vals)

    for pc_key in [k for k in raw_blocks[0] if k.endswith('/per_class')]:
        tables = [b[pc_key] for b in raw_blocks if pc_key in b]
        merged = {}
        for cls in tables[0]:
            rows = [t[cls] for t in tables if cls in t]
            row = dict(index=rows[0]['index'])
            assert len({r['n_gt'] for r in rows}) == 1, \
                f'{pc_key}:{cls} n_gt differs across passes — defect'
            row['n_gt'] = int(rows[0]['n_gt'])
            row['n_pred'] = sum(r['n_pred'] for r in rows) / len(rows)
            for mk in [m for m in rows[0] if m.startswith(('AP_', 'rec_'))]:
                vals = [r[mk] for r in rows if r.get(mk) is not None]
                row[mk] = (sum(vals) / len(vals)) if vals else None
            merged[cls] = row
        mean[pc_key] = merged
    return mean, raw_blocks


def eval_stage(run, stage, ckpt, all6=False, passes=1, out_dir=None,
               task_id_mode='oracle', geometry='pipeline', sched='EOPT',
               pooled=False, model_type='UniDet3D'):
    """task_id_mode: 'oracle' (per-dataset vocabulary) or 'unified' (one
    vocabulary sorted(C_k) for all seen datasets). pooled=True adds one
    pooled indoor_eval over all scenes. Non-oracle results default to
    incremental/results/{run}_{p2|p2b|p3|p3b}/."""
    from .config_builders import build_eval_cfg
    m = get_manifest()
    cfg = build_eval_cfg(stage, include_unseen=all6,
                         task_id_mode=task_id_mode, geometry=geometry,
                         pooled=pooled, model_type=model_type)
    datasets = list(cfg.test_evaluator['datasets'])
    suffix = {'oracle': '', 'unified': '_p2'}[task_id_mode]
    if task_id_mode == 'unified' and geometry == 'uniform':
        suffix = '_p2b'
    if pooled:
        suffix = '_p3b' if geometry == 'uniform' else '_p3'
    work_dir = osp.join(REPO, 'work_dirs', 'incremental', run,
                        f'eval_stage{stage}{suffix}')
    per_pass = run_eval(cfg, ckpt, work_dir, passes, stage=stage)
    nested, mean = summarize(per_pass, datasets)
    pooled_mean, pooled_raw = extract_pooled(per_pass)
    result = dict(
        run=run, stage=stage, dataset_at_stage=m.dataset_at(stage),
        seen_datasets=m.stage_order[:stage],
        include_unseen=all6, ckpt=osp.abspath(ckpt), passes=passes,
        task_id_mode=task_id_mode, geometry=geometry, sched=sched,
        pooled=pooled, model_type=model_type,
        manifest=osp.realpath(MANIFEST_PATH),
        protocol=(('P3b' if geometry == 'uniform' else 'P3') if pooled else
                  {'oracle': 'P0', 'unified': 'P2'}[task_id_mode]
                  + ('b' if geometry == 'uniform' else '')),
        timestamp=datetime.datetime.now().isoformat(),
        mean=mean, per_pass=nested)
    if getattr(run_eval, 'last_waiver', None):
        result['analysis_only'] = True
        result['analysis_only_reasons'] = \
            run_eval.last_waiver['reasons']
    if pooled:
        result['pooled'] = pooled_mean
        result['pooled_per_pass'] = pooled_raw
    out_dir = out_dir or osp.join(RESULTS_ROOT, run + suffix)
    os.makedirs(out_dir, exist_ok=True)
    out = osp.join(out_dir, f'stage_{stage}.json')
    with open(out, 'w') as f:
        # under a unified vocabulary the per-dataset per-class keys can carry
        # NaN (a class predicted in a dataset with no GT box of it); pooled
        # files are sanitised to strict JSON, per-stage files are not
        if pooled:
            json.dump(_denan(result), f, indent=1, allow_nan=False)
        else:
            json.dump(result, f, indent=1)
    print(f'wrote {out}')
    for d in datasets:
        print(f"  {d}: mAP25={mean[d].get('mAP_0.25', float('nan')):.4f} "
              f"mAP50={mean[d].get('mAP_0.50', float('nan')):.4f}"
              + ('  [unseen/ref-only]' if d not in m.stage_order[:stage]
                 else ''))
    if pooled:
        p = result['pooled']
        print(f"  POOLED  mAP25={p.get('pooled/mAP_0.25', -1):.4f}"
              f"  mAP50={p.get('pooled/mAP_0.50', -1):.4f}"
              f"  (unweighted class mean = the reported number)")
        print(f"  POOLED  micro_mAP25={p.get('pooled/micro_mAP_0.25', -1):.4f}"
              f"  micro_mAP50={p.get('pooled/micro_mAP_0.50', -1):.4f}"
              f"  (GT-count weighted, a retention diagnostic)")
        print(f"          n_classes_scored="
              f"{p.get('pooled/n_classes_scored')}"
              f"  n_gt_boxes={p.get('pooled/n_gt_boxes')}"
              f"  n_scenes={p.get('pooled/n_scenes')}")
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run', required=True)
    p.add_argument('--stage', type=int, required=True)
    p.add_argument('--ckpt', required=True)
    p.add_argument('--all6', action='store_true')
    p.add_argument('--passes', type=int, default=1)
    p.add_argument('--out-dir')
    p.add_argument('--task-id-mode', default='oracle',
                   choices=['oracle', 'unified'])
    p.add_argument('--geometry', default='pipeline',
                   choices=['pipeline', 'uniform'],
                   help='uniform: one dataset-agnostic NMS/geometry setting')
    p.add_argument('--sched', default='EOPT',
                   help='schedule label of the evaluated ckpt (EOPT/256)')
    p.add_argument('--pooled', action='store_true',
                   help='one pooled indoor_eval over all seen datasets'
                        ' (requires --task-id-mode unified)')
    p.add_argument('--model-type', default='UniDet3D',
                   help='detector for the unified readout (a method with '
                        'test-time components)')
    args = p.parse_args()
    eval_stage(args.run, args.stage, args.ckpt, all6=args.all6,
               passes=args.passes, out_dir=args.out_dir,
               task_id_mode=args.task_id_mode, geometry=args.geometry,
               sched=args.sched, pooled=args.pooled,
               model_type=args.model_type)


if __name__ == '__main__':
    main()


"""Score neutral prediction files with the reported pooled metric.

Reads a ground-truth file (protocol/gt_val_stage6.pkl) and one or more
prediction files (protocol/FORMAT.md), rebuilds the mmdet3d box objects
exactly, and runs the same code as the in-runner metric
(`IndoorMetricPooled._remap_and_partition`, `_per_dataset_metrics`,
`_pooled_block`). With several prediction files (one per evaluation pass)
the pooled numbers are averaged, as the reported number is.

Needs the unidet3d_b environment (mmdet3d 1.4) for the box IoU operators;
the detector that produced the predictions can live in any framework.

CLI (repository root):
  python -m protocol.score --gt protocol/gt_val_stage6.pkl \
      --pred work_dirs/export/ft_seed0/pred_pass0.pkl \
             work_dirs/export/ft_seed0/pred_pass1.pkl [--out score.json]
"""
import argparse
import json

import numpy as np
import torch

from protocol import neutral_format as nf

HEADLINE = ('pooled/mAP_0.25', 'pooled/mAP_0.50',
            'pooled/micro_mAP_0.25', 'pooled/micro_mAP_0.50')


def _boxes(rec):
    from mmdet3d.structures import DepthInstance3DBoxes
    # origin (0.5, 0.5, 0) = the internal bottom-centre convention: no shift,
    # so the tensor is restored bit for bit
    return DepthInstance3DBoxes(torch.from_numpy(rec['boxes']), box_dim=7,
                                with_yaw=rec['with_yaw'],
                                origin=(0.5, 0.5, 0))


def build_results(gt_path, pred_path, allow_missing=False):
    gh, grecs = nf.read(gt_path)
    ph, precs = nf.read(pred_path)
    assert gh['kind'] == 'gt' and ph['kind'] == 'pred'
    assert list(ph['classes']) == list(gh['classes']), (
        'prediction vocabulary differs from the ground-truth file: labels '
        'must index the stage vocabulary listed in protocol/stage_classes.csv')
    by_key = {}
    for r in precs:
        k = (r['dataset'], r['scene'])
        assert k not in by_key, f'duplicate prediction record {k}'
        by_key[k] = r
    results, missing = [], []
    for g in grecs:  # ground-truth order = the runner's scene order
        k = (g['dataset'], g['scene'])
        p = by_key.pop(k, None)
        if p is None:
            missing.append(k)
            p = nf.make_record(g['dataset'], g['scene'], np.zeros((0, 7)),
                               [], [], g['with_yaw'])
        eval_ann = dict(gt_bboxes_3d=_boxes(g),
                        gt_labels_3d=np.asarray(g['labels'], np.int64))
        pred = dict(bboxes_3d=_boxes(p),
                    scores_3d=torch.from_numpy(p['scores']),
                    labels_3d=torch.from_numpy(p['labels']),
                    dataset=g['dataset'])
        results.append((eval_ann, pred))
    assert not by_key, f'{len(by_key)} prediction records match no GT scene, ' \
        f'e.g. {next(iter(by_key))}'
    if missing and not allow_missing:
        raise AssertionError(
            f'{len(missing)} of {len(grecs)} scenes have no prediction record '
            f'(e.g. {missing[0]}); pass --allow-missing to score them as '
            f'empty')
    return gh, results, missing


def score_one(gt_path, pred_path, allow_missing=False):
    from mmengine.logging import MMLogger
    from mmdet3d.structures import get_box_type
    from incremental.metric import IndoorMetricPooled
    gh, results, missing = build_results(gt_path, pred_path, allow_missing)
    datasets = list(gh['datasets'])
    metric = IndoorMetricPooled(
        datasets=datasets,
        datasets_classes=[list(gh['classes']) for _ in datasets],
        datasets_canonical_classes=[gh['datasets_canonical_classes'][d]
                                    for d in datasets])
    logger = MMLogger.get_current_instance()
    ann_infos, pred_results = metric._remap_and_partition(results)
    _, box_mode_3d = get_box_type(gh.get('box_type_3d', 'depth'))
    out = metric._per_dataset_metrics(ann_infos, pred_results, box_mode_3d,
                                      logger)
    anns = [a for per in ann_infos for a in per]
    preds = [p for per in pred_results for p in per]
    out.update(metric._pooled_block(anns, preds, metric.pooled_classes,
                                    box_mode_3d, logger, 'pooled'))
    out['n_missing_scenes'] = len(missing)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--gt', required=True)
    p.add_argument('--pred', required=True, nargs='+',
                   help='one file per evaluation pass; pooled numbers are '
                        'averaged over them')
    p.add_argument('--allow-missing', action='store_true')
    p.add_argument('--out')
    args = p.parse_args()
    per_pass = [score_one(args.gt, f, args.allow_missing) for f in args.pred]
    summary = {k: float(np.mean([r[k] for r in per_pass])) for k in HEADLINE}
    per_dataset = {}
    for k in per_pass[0]:
        if k.endswith(('/mAP_0.25', '/mAP_0.50')) and not k.startswith('pooled'):
            per_dataset[k] = float(np.mean([r[k] for r in per_pass]))
    for i, r in enumerate(per_pass):
        print(f"pass {i}: pooled mAP25={r['pooled/mAP_0.25']:.6f} "
              f"mAP50={r['pooled/mAP_0.50']:.6f} "
              f"(classes scored {r['pooled/n_classes_scored']}, "
              f"scenes {r['pooled/n_scenes']}, missing {r['n_missing_scenes']})")
    print('mean over passes: ' + '  '.join(
        f'{k}={v:.4f}' for k, v in summary.items()))
    if args.out:
        with open(args.out, 'w') as f:
            json.dump(dict(gt=args.gt, pred=args.pred, mean=summary,
                           per_dataset_mean=per_dataset,
                           per_pass=[{k: v for k, v in r.items()
                                      if not k.endswith('/per_class')}
                                     for r in per_pass]), f, indent=1)
        print(f'wrote {args.out}')


if __name__ == '__main__':
    main()


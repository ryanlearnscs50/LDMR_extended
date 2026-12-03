"""Run a UniDet3D checkpoint through the reported evaluation and write its
predictions (and the ground truth) as neutral files.

Uses exactly the evaluation config of the reported number
(`build_eval_cfg(stage, task_id_mode='unified', geometry='uniform',
pooled=True)`); the only change is the evaluator, which writes the
(ground truth, prediction) pairs it receives before computing the usual
pooled metric. The in-runner metric of each pass is written next to the
predictions, so `protocol/score.py` can be checked against it.

CLI (repository root, unidet3d_b environment, one GPU):
  python -m protocol.export_predictions \
      --ckpt work_dirs/incremental/ft_seed0/stage6/epoch_160.pth \
      --out-dir work_dirs/export/ft_seed0 [--stage 6] [--passes 2] [--gt-out protocol/gt_val_stage6.pkl]

Writes <out-dir>/pred_pass{i}.pkl, <out-dir>/gt_pass{i}.pkl and
<out-dir>/inrunner_pass{i}.json.
"""
import argparse
import copy
import json
import os
import os.path as osp
import shutil

from mmdet3d.registry import METRICS

from incremental.metric import IndoorMetricPooled
from protocol import neutral_format as nf


@METRICS.register_module()
class IndoorMetricPooledDump(IndoorMetricPooled):
    """IndoorMetricPooled that also writes its inputs as neutral files."""

    def __init__(self, dump_pred=None, dump_gt=None, **kwargs):
        super().__init__(**kwargs)
        self.dump_pred = dump_pred
        self.dump_gt = dump_gt

    def process(self, data_batch, data_samples):
        n0 = len(self.results)
        super().process(data_batch, data_samples)
        for (_, pred), ds in zip(self.results[n0:], data_samples):
            pred['scene'] = nf.scene_key(ds['lidar_path'])

    def compute_metrics(self, results):
        preds, gts = [], []
        for eval_ann, p in results:
            ds = p['dataset']
            preds.append(nf.make_record(
                ds, p['scene'], p['bboxes_3d'].tensor.numpy(),
                p['scores_3d'].numpy(), p['labels_3d'].numpy(),
                p['bboxes_3d'].with_yaw))
            g = eval_ann['gt_bboxes_3d']
            gts.append(nf.make_record(
                ds, p['scene'], g.tensor.numpy(),
                [1.0] * len(g), eval_ann['gt_labels_3d'], g.with_yaw))
        box_type = self.dataset_meta.get('box_type_3d', 'depth')
        nf.write(self.dump_pred, preds, self.pooled_classes, kind='pred',
                 box_type_3d=box_type)
        canonical = dict(zip(self.datasets, self.datasets_canonical_classes))
        nf.write(self.dump_gt, gts, self.pooled_classes, kind='gt',
                 box_type_3d=box_type, datasets=list(self.datasets),
                 datasets_canonical_classes=canonical,
                 label_space='canonical per dataset')
        return super().compute_metrics(results)


def export(ckpt, out_dir, stage=6, passes=1):
    from mmengine.runner import Runner
    from incremental.config_builders import build_eval_cfg
    from incremental.eval_guard import assert_single_snapshot
    os.makedirs(out_dir, exist_ok=True)
    cfg = build_eval_cfg(stage, task_id_mode='unified', geometry='uniform',
                         pooled=True)
    assert_single_snapshot(cfg, ckpt, stage=stage)
    cfg = copy.deepcopy(cfg)
    cfg.load_from = ckpt
    cfg.work_dir = osp.join(out_dir, 'runner')
    ev = dict(cfg.test_evaluator)
    ev['type'] = 'IndoorMetricPooledDump'
    ev['dump_pred'] = osp.join(out_dir, 'pred_pass0.pkl')
    ev['dump_gt'] = osp.join(out_dir, 'gt_pass0.pkl')
    cfg.test_evaluator = ev
    cfg.val_evaluator = ev
    runner = Runner.from_cfg(cfg)
    metric = runner.test_loop.evaluator.metrics[0]
    for i in range(passes):
        metric.dump_pred = osp.join(out_dir, f'pred_pass{i}.pkl')
        metric.dump_gt = osp.join(out_dir, f'gt_pass{i}.pkl')
        res = runner.test()
        keep = {k: v for k, v in res.items()
                if k.startswith('pooled/') and not k.endswith('/per_class')}
        keep['per_dataset'] = {k: v for k, v in res.items()
                               if '/mAP_' in k and not k.startswith('pooled')}
        with open(osp.join(out_dir, f'inrunner_pass{i}.json'), 'w') as f:
            json.dump(dict(ckpt=osp.abspath(ckpt), stage=stage, pass_index=i,
                           metrics=keep), f, indent=1)
        print(f"[export] pass {i}: pooled mAP25={keep['pooled/mAP_0.25']:.6f}"
              f" mAP50={keep['pooled/mAP_0.50']:.6f} -> {metric.dump_pred}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', required=True)
    p.add_argument('--out-dir', required=True)
    p.add_argument('--stage', type=int, default=6)
    p.add_argument('--passes', type=int, default=1)
    p.add_argument('--gt-out', help='also copy pass 0 ground truth here')
    args = p.parse_args()
    export(args.ckpt, args.out_dir, stage=args.stage, passes=args.passes)
    if args.gt_out:
        shutil.copyfile(osp.join(args.out_dir, 'gt_pass0.pkl'), args.gt_out)
        print(f'[export] ground truth -> {args.gt_out}')


if __name__ == '__main__':
    main()


#!/usr/bin/env python3
"""Export native UniDet3D detection annotations for the legacy TR3D runtime.

Run in the modern host environment. Reuse native dataset parsers and label
spaces; preserve original point files and native gravity-centered boxes.
"""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import pickle
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--upstream-root', type=Path, required=True)
    parser.add_argument('--roots-json', type=Path, required=True)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--split', choices=['train', 'val'], required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('output exists')
    sys.path.insert(0, str(args.upstream_root.absolute()))
    import numpy as np
    import torch
    from mmengine.config import Config
    from mmengine.registry import init_default_scope
    from mmdet3d.registry import DATASETS
    import unidet3d
    from ldmr_unidet3d.dataset_configuration import protocol_from_config
    from ldmr_unidet3d.dataset_protocol import native_dataset_from_path
    from ldmr_unidet3d.sequence import sha256
    init_default_scope('mmdet3d')
    cfg = Config.fromfile(str(args.upstream_root /
        'configs/unidet3d_1xb8_scannet_s3dis_multiscan_3rscan_scannetpp_arkitscenes.py'))
    protocol = protocol_from_config(cfg)
    if args.dataset not in protocol.classes:
        parser.error('unknown dataset')
    roots = json.loads(args.roots_json.read_text())
    records, annotations = [], {}
    for original in cfg[args.split + '_dataloader'].dataset.datasets:
        if native_dataset_from_path(original['data_root']) != args.dataset:
            continue
        item = deepcopy(original)
        item.update(data_root=roots[args.dataset], pipeline=[], test_mode=True,
                    load_eval_anns=True)
        item.pop('partition', None)
        dataset = DATASETS.build(item)
        annotations[str(Path(dataset.ann_file).absolute())] = sha256(dataset.ann_file)
        for index in range(len(dataset)):
            info = dataset.get_data_info(index)
            ann = info['eval_ann_info']
            box = ann['gt_bboxes_3d']
            boxes = torch.cat((box.gravity_center, box.tensor[:, 3:]), dim=1).cpu().numpy()
            local = np.asarray(ann['gt_labels_3d'], dtype=np.int64)
            if (np.any(local < 0) or np.any(local >= len(protocol.classes[args.dataset]))
                    or not np.isfinite(boxes).all() or np.any(boxes[:, 3:6] < 0)):
                raise ValueError('native GT box or label contract mismatch')
            global_labels = np.asarray(protocol.local_to_global[args.dataset], dtype=np.int64)[local]
            points = str(Path(info['lidar_points']['lidar_path']).absolute())
            if not Path(points).is_file():
                raise FileNotFoundError(points)
            sid = protocol.scene_key(args.dataset, Path(points).name)
            alignment = np.asarray(info['axis_align_matrix'], dtype=np.float32) if args.dataset == 'scannet' else np.eye(4, dtype=np.float32)
            records.append(dict(sample_idx=sid, point_cloud=dict(lidar_idx=sid),
                lidar_points=dict(lidar_path=points), dataset=args.dataset,
                annos=dict(gt_num=len(boxes), gt_boxes_upright_depth=boxes,
                    **{'class': global_labels}, native_class=local, axis_align_matrix=alignment)))
    if not records or len({r['sample_idx'] for r in records}) != len(records):
        raise ValueError('empty export or duplicate qualified scene IDs')
    payload = dict(format_version=1, protocol_id=protocol.identity,
        global_classes=protocol.global_classes, dataset_classes=protocol.classes,
        dataset=args.dataset, split=args.split, annotations_sha256=annotations,
        coordinate_policy='native_depth_gravity; align ScanNet points only',
        records=records)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('xb') as stream:
        pickle.dump(payload, stream)
    print(json.dumps(dict(dataset=args.dataset, split=args.split, scenes=len(records),
                          output=str(args.output), sha256=sha256(args.output))))


if __name__ == '__main__':
    main()

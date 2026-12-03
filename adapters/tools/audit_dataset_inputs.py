#!/usr/bin/env python3
"""Check prepared native UniDet3D data, both splits, without detector training."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--upstream-root', type=Path, required=True)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('output already exists')
    sys.path.insert(0, str(args.upstream_root.absolute()))
    from mmengine.config import Config
    from mmengine.registry import init_default_scope
    from mmdet3d.registry import DATASETS
    import unidet3d
    from ldmr_unidet3d.dataset_protocol import DATASET_ORDER, native_dataset_from_path
    from ldmr_unidet3d.sequence import sha256
    if args.dataset not in DATASET_ORDER:
        parser.error('unknown native dataset')
    base = Config.fromfile(str(args.upstream_root /
        'configs/unidet3d_1xb8_scannet_s3dis_multiscan_3rscan_scannetpp_arkitscenes.py'))
    init_default_scope('mmdet3d')
    result = dict(dataset=args.dataset, root=str(args.data_root.absolute()), splits={})
    split_files = {}
    for split in ('train', 'val'):
        files = set()
        parts = []
        for original in base[split + '_dataloader'].dataset.datasets:
            if native_dataset_from_path(original['data_root']) != args.dataset:
                continue
            cfg = dict(original)
            cfg['data_root'] = str(args.data_root.absolute())
            cfg.pop('partition', None)
            required_masks = set()
            def inspect_pipeline(transforms):
                for transform in transforms:
                    if transform['type'] == 'LoadAnnotations3D_':
                        for flag, key in (('with_mask_3d', 'pts_instance_mask_path'),
                                          ('with_seg_3d', 'pts_semantic_mask_path'),
                                          ('with_sp_mask_3d', 'super_pts_path')):
                            if transform.get(flag, False):
                                required_masks.add(key)
                    inspect_pipeline(transform.get('transforms', []))
            inspect_pipeline(cfg['pipeline'])
            dataset = DATASETS.build(cfg)
            if not len(dataset):
                raise ValueError('empty native dataset split')
            for index in range(len(dataset)):
                info = dataset.get_data_info(index)
                point = Path(info['lidar_points']['lidar_path'])
                if not point.is_file() or point.stat().st_size % 24:
                    raise ValueError(f'missing or malformed XYZRGB file: {point}')
                count = point.stat().st_size // 24
                for key in required_masks:
                    path = Path(info[key])
                    if not path.is_file() or path.stat().st_size != count * 8:
                        raise ValueError(f'point-mask row mismatch: {path}')
                files.add(str(point.resolve()))
            sample = dataset[0]
            if not isinstance(sample, dict) or 'inputs' not in sample:
                raise ValueError('native pipeline did not produce a batch')
            ann = Path(dataset.ann_file)
            parts.append(dict(annotation=str(ann), sha256=sha256(ann), scenes=len(dataset)))
        if not parts:
            raise ValueError('native config lacks requested split')
        split_files[split] = files
        result['splits'][split] = dict(parts=parts, unique_point_files=len(files))
    if split_files['train'] & split_files['val']:
        raise ValueError('training/validation point-file overlap')
    result['status'] = 'passed'
    result['scope'] = 'Native metadata, all point/mask file lengths, split disjointness, first transformed sample per annotation; no model accuracy claim'
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()

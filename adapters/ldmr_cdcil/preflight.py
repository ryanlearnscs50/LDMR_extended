"""Full native data and config checks; CPU checks are not GPU training proof."""
import hashlib
import json
from pathlib import Path

from .contract import ORDER, REFERENCE, PROTOCOL_ID, stage_spec
from .configuration import training_config, evaluation_config


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20), b''):
            h.update(chunk)
    return h.hexdigest()


def required_mask_fields(pipeline):
    """Check only files consumed by the configured annotation loaders."""
    fields = set()
    for transform in pipeline.transforms:
        for flag, field in (
                ('with_sp_mask_3d', 'super_pts_path'),
                ('with_seg_3d', 'pts_semantic_mask_path'),
                ('with_mask_3d', 'pts_instance_mask_path')):
            if getattr(transform, flag, False):
                fields.add(field)
        nested = getattr(transform, 'transforms', None)
        if nested is not None and hasattr(nested, 'transforms'):
            fields.update(required_mask_fields(nested))
    return fields


def run(roots, output, backbone, seed=0, workers=0, check_samples=True):
    import numpy as np
    from mmengine.registry import init_default_scope
    from mmdet3d.registry import DATASETS, MODELS
    from incremental.manifest import get_manifest
    init_default_scope('mmdet3d')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    evidence = dict(protocol_id=PROTOCOL_ID, status='running', stages=[], annotations={},
                    checks='CPU full metadata, file coverage, sample pipelines and model schemas')
    points = {'train': set(), 'val': set()}
    m = get_manifest()
    try:
        for stage in range(1, 7):
            spec = stage_spec(stage)
            cfg = training_config(stage, roots, output/f'stage{stage}', backbone,
                previous=output/f'stage{stage}/init_from_prev.pth' if stage > 1 else None,
                seed=seed, workers=workers)
            assert list(cfg.model.decoder.datasets_classes[-1]) == spec['classes']
            assert len(set(n for group in cfg.model.decoder.datasets_classes for n in group)) == len(spec['classes'])
            assert cfg.model.criterion.matcher.type == 'UniMatcher'
            row = dict(spec, splits={})
            for split in ('train', 'val'):
                dataset = DATASETS.build(cfg[split+'_dataloader'].dataset)
                full_count = 0
                for child in dataset.datasets:
                    required_masks = required_mask_fields(child.pipeline)
                    n = len(child.data_address) if child.serialize_data else len(child.data_list)
                    full_count += n
                    evidence['annotations'][child.ann_file] = sha256(child.ann_file)
                    for index in range(n):
                        info = child.get_data_info(index)
                        point = Path(info['lidar_points']['lidar_path'])
                        if not point.is_file():
                            raise FileNotFoundError(point)
                        points[split].add(str(point.resolve()))
                        for key in required_masks:
                            if key not in info:
                                raise ValueError(f'required pipeline input missing: {key}')
                            if not Path(info[key]).is_file():
                                raise FileNotFoundError(info[key])
                    if check_samples:
                        sample = child[0]
                        if sample is None:
                            raise ValueError('native pipeline returned no sample')
                        if split == 'train':
                            labels = sample['data_samples'].gt_instances_3d.labels_3d
                            if len(labels) and (int(labels.min()) < 0 or int(labels.max()) >= len(spec['classes'])):
                                raise ValueError('training labels outside revealed head')
                expected = spec['train_scenes' if split == 'train' else 'validation_scenes']
                if full_count != expected:
                    raise ValueError(f'{spec["dataset"]} {split} full population {full_count} != {expected}')
                if split == 'train' and len(dataset) != spec['samples_per_epoch']:
                    raise ValueError('partition sampling exposure differs')
                row['splits'][split] = dict(full_scenes=full_count, epoch_samples=len(dataset))
            # Actual model construction verifies the growing head, including no-object.
            model = MODELS.build(cfg.model)
            assert model.state_dict()['decoder.outs_cls.2.weight'].shape[0] == spec['head_rows']
            del model
            cfg.dump(str(output/f'stage{stage}.py'))
            evidence['stages'].append(row)
        if points['train'] & points['val']:
            raise ValueError('train/validation point overlap')
        evaluation = evaluation_config(6, roots, output/'eval', output/'stage6/epoch_160.pth', workers)
        assert evaluation.test_evaluator.type == 'IndoorMetricPooled'
        assert all(list(c) == m.revealed(6) for c in evaluation.model.decoder.datasets_classes)
        assert evaluation.model.use_superpoints == [False]*6
        assert evaluation.model.fast_nms == [True]*6
        assert evaluation.model.test_cfg.iou_thr == [.5]*6
        evaluation.dump(str(output/'evaluation.py'))
        if len(points['val']) != 1068:
            raise ValueError('final evaluation must cover 1068 unique scenes')
        evidence.update(status='cpu_preflight_passed', validation_scenes=len(points['val']),
                        backbone_present=Path(backbone).is_file(),
                        reference_files={str(p.relative_to(REFERENCE)):sha256(p)
                            for p in REFERENCE.rglob('*') if p.is_file() and '__pycache__' not in p.parts})
    except Exception as exc:
        evidence.update(status='failed', error=repr(exc))
        raise
    finally:
        (output/'report.json').write_text(json.dumps(evidence, indent=2)+'\n')
    return evidence

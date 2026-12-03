"""Original TR3D inference pipeline for old-only dataset pseudo supervision."""
from copy import deepcopy


def configure_teacher_head(head, protocol, stage):
    """Mask unseen union rows before original TR3D top-k and class NMS."""
    seen = {protocol.global_classes.index(n) for n in protocol.seen_classes(stage-1)}
    if head.n_classes != len(protocol.global_classes):
        raise ValueError('TR3D teacher head differs from native union vocabulary')
    head.evaluation_classes_mask = [index in seen for index in range(head.n_classes)]


def teacher_dataset_config(cfg, exports, protocol, stage, scene_limit=None):
    if (stage < 2 or cfg['dataset_incremental']['stage'] != stage - 1
            or cfg['dataset_incremental']['protocol_id'] != protocol.identity
            or cfg['model']['head']['n_classes'] != len(protocol.global_classes)
            or tuple(cfg['dataset_incremental']['global_classes']) != protocol.global_classes):
        raise ValueError('TR3D teacher must describe the preceding native dataset stage')
    if scene_limit is not None and (type(scene_limit) is not int or scene_limit < 1):
        raise ValueError('positive teacher diagnostic limit required')
    item = deepcopy(cfg['data']['test'])
    item.update(ann_files=[exports[protocol.current_dataset(stage)]['train']],
        test_mode=True, filter_empty_gt=False, max_scenes=scene_limit)
    if any(k in item for k in ('pseudo_path', 'pseudo_stage', 'teacher_sha256', 'pseudo_sha256')):
        raise ValueError('teacher inference cannot attach pseudo targets')
    allowed = {'LoadPointsFromFile','GlobalAlignment','MultiScaleFlipAug3D',
        'PointSample','NormalizePointsColor','NormalizeNativeDatasetColor','DefaultFormatBundle3D','Collect3D'}
    def check(pipeline):
        for transform in pipeline:
            kind = transform['type']
            if kind not in allowed:
                raise ValueError('TR3D teacher requires the annotation-free native inference pipeline')
            if kind == 'Collect3D' and transform['keys'] != ['points']:
                raise ValueError('TR3D teacher may collect points only')
            if kind == 'DefaultFormatBundle3D' and transform.get('with_label', True):
                raise ValueError('TR3D teacher formatting cannot include labels')
            check(transform.get('transforms', []))
    check(item['pipeline'])
    return item

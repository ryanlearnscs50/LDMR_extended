"""Shared annotation-free native geometry for teachers and online LD."""
from copy import deepcopy


def inference_pipeline(native):
    pipeline = deepcopy(native)
    for step in pipeline:
        # Sealed JSON contexts turn native scale tuples into lists. Restore
        # the constructor's exact tuple schema without changing scale values.
        if step['type'] == 'MultiScaleFlipAug3D' and isinstance(step.get('img_scale'), list):
            scale = step['img_scale']
            step['img_scale'] = ([tuple(v) for v in scale] if scale and isinstance(scale[0], (list, tuple))
                                 else tuple(scale))
        if step['type'] == 'LoadAnnotations3D_':
            step.update(with_bbox_3d=False, with_label_3d=False, with_mask_3d=False,
                        with_seg_3d=False, with_sp_mask_3d=True)
        if step['type'] == 'Pack3DDetInputs_':
            step.update(keys=['points', 'sp_pts_mask'], meta_keys=['lidar_path'])
    result = []
    for step in pipeline:
        result.append(step)
        if step['type'] == 'LoadAnnotations3D_':
            result.append(dict(type='LDMRCompactSuperpoints'))
    return result


def geometry_record(info):
    keys = ('lidar_points', 'lidar_path', 'super_pts_path', 'axis_align_matrix')
    return {key: deepcopy(info[key]) for key in keys if key in info}


def geometry_dataset(manifest, pipeline):
    from mmengine.dataset import BaseDataset
    # Records already contain absolute native point/superpoint paths. The
    # generic BaseDataset default adds an img_path prefix for image datasets.
    return BaseDataset(ann_file=str(manifest), data_prefix={}, test_mode=True,
                       pipeline=inference_pipeline(pipeline))



def validate_geometry_sample(sample):
    data = sample['data_samples']
    # Native Pack3DDetInputs_ stores superpoints in gt_pts_seg. Its field name
    # describes the container; the superpoint partition is an inference input.
    if (set(sample['inputs']) != {'points'}
            or set(data.gt_instances_3d.keys())
            or set(data.gt_pts_seg.keys()) != {'sp_pts_mask'}):
        raise ValueError('native LD inference pipeline leaked annotation targets')
    count = len(sample['inputs']['points'])
    if len(data.gt_pts_seg.sp_pts_mask) != count:
        raise ValueError('native LD point/superpoint row mismatch')
    return count


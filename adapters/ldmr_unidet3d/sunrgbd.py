"""SUN40 protocol and annotation-free query grouping; no detector imports."""
import ast
import hashlib
from functools import lru_cache
import json
from pathlib import Path
import runpy

import numpy as np

from .protocol import ScanNet35Protocol

ROOT = Path(__file__).resolve().parents[2]
SUN_CONFIGS = {
    'sunrgbd40_s5_freqorder': 'tr3d_dynamic_head_8x5_pseudo_memory_ld_design2_reviewing_52211.py',
    'sunrgbd40_s3_20_10_10_freqorder': 'tr3d_dynamic_head_20x10x10_pseudo_memory_ld_design2_reviewing_521.py',
    'sunrgbd40_s10_freqorder_split': 'tr3d_dynamic_head_4x10_pseudo_memory_ld_design2_reviewing_6111111111.py',
}


class SunRGBD40Protocol(ScanNet35Protocol):
    dataset = 'sunrgbd'
    box_dim = 7

    def __init__(self, stage_setting='sunrgbd40_s5_freqorder'):
        mapping = runpy.run_path(str(ROOT/'configs/_base_/class_mappings/sunrgbd_40class_mapping.py'))
        self.stages = mapping['get_stage_definitions'](stage_setting=stage_setting)
        self.names = tuple(n for s in self.stages for n in s['class_names'])
        self.raw_ids = tuple(range(40))  # original SUN box labels, not NYU40 point semantics
        self.stage_setting = stage_setting
        self.identity = hashlib.sha256(json.dumps(dict(dataset='sunrgbd40', names=self.names,
            boxes='upright_depth_gravity_obb7', stages=[s['class_indices'] for s in self.stages]),
            sort_keys=True).encode()).hexdigest()


def policy_source(setting):
    try:
        return ROOT/'configs/incremental/sunrgbd'/SUN_CONFIGS[setting]
    except KeyError:
        raise ValueError('unsupported SUN40 class policy') from None


def policy_sections(setting):
    """Evaluate only original literal policy assignments, without legacy MMCV.

    The original configs also construct a legacy detector. Their policy dicts
    are self-contained assignments, so importing the detector is unnecessary.
    """
    path = policy_source(setting)
    wanted = {'scene_memory_config', 'pseudo_label_config', 'reviewing', 'SCORING', 'epoch_map'}
    nodes = [n for n in ast.parse(path.read_text()).body if isinstance(n, ast.Assign)
             and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name)
             and n.targets[0].id in wanted]
    scope = {'__builtins__': {'dict': dict}}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), scope)
    if wanted - scope.keys():
        raise ValueError('original SUN policy sections are incomplete')
    return {k: scope[k] for k in wanted}


def voxel_groups(points, voxel_size=.05):
    """Deterministic geometry-only groups, retaining exact original point rows."""
    points = np.asarray(points)
    if (points.ndim != 2 or points.shape[1] != 6 or not len(points)
            or not np.isfinite(points).all() or not np.isfinite(voxel_size) or voxel_size <= 0):
        raise ValueError('SUN grouping requires finite nonempty XYZRGB and positive voxel size')
    coords = np.floor(points[:, :3].astype(np.float64)/voxel_size)
    if np.any(np.abs(coords) >= 2**62):
        raise ValueError('SUN grouping coordinates exceed integer bounds')
    return np.unique(coords.astype(np.int64), axis=0, return_inverse=True)[1].astype(np.int64)


def convert_info(info, protocol, data_root, group_path, voxel_size):
    ann = info['annos']
    labels = np.asarray(ann.get('class',np.empty(0,np.int64)))
    boxes = np.asarray(ann.get('gt_boxes_upright_depth',np.empty((0,7))))
    names = np.asarray(ann.get('name',np.empty(0,str)))
    if (ann['gt_num'] != len(labels) or labels.dtype.kind not in 'iu' or labels.ndim != 1 or boxes.shape != (len(labels),7)
            or names.shape != labels.shape or np.any((labels < 0) | (labels >= 40))
            or not np.isfinite(boxes).all() or np.any(boxes[:, 3:6] < 0)
            or any(str(n) != protocol.names[int(c)] for n,c in zip(names, labels))
            or info['point_cloud']['num_features'] != 6):
        raise ValueError('SUN metadata class names/indices or rotated boxes do not match the original protocol')
    return dict(sample_idx=f"{int(info['point_cloud']['lidar_idx']):06d}",
        lidar_points=dict(num_pts_feats=6, lidar_path=str((Path(data_root)/info['pts_path']).absolute())),
        super_pts_path=str(Path(group_path).absolute()), axis_align_matrix=np.eye(4).tolist(),
        instances=[dict(bbox_3d=b.astype(float).tolist(),bbox_label_3d=int(c)) for b,c in zip(boxes,labels)],
        ldmr_protocol_id=protocol.identity,ldmr_semantic_space='sunrgbd40_boxes',
        ldmr_query_grouping=dict(type='geometry_voxels',voxel_size=voxel_size))


def restore_v2_instances(row, official_scenes, protocol):
    """Append missing official cuboids after verifying the original SUN text export."""
    scene = int(row['sample_idx'])
    if not 1 <= scene <= len(official_scenes):
        raise ValueError(f'SUN scene {scene} is outside the v2 annotation index')
    expected = []
    for obj in np.atleast_1d(official_scenes[scene - 1].groundtruth3DBB):
        name = obj.classname.strip().lower()
        if name not in protocol.names:
            continue
        # Reproduce the v2 text export's six-decimal fields and the host's
        # horizontal size order. Preserve the historical yaw convention.
        center = np.round(obj.centroid, 6)
        dimensions = 2 * np.round(np.abs(obj.coeffs[[1, 0, 2]]), 6)
        direction = np.round(obj.orientation[:2], 6)
        box = np.r_[center, dimensions, np.arctan2(direction[1], direction[0])]
        if box.shape != (7,) or not np.isfinite(box).all():
            raise ValueError(f'Invalid v2 cuboid in SUN scene {scene}')
        expected.append(dict(bbox_label_3d=protocol.names.index(name), bbox_3d=box.tolist()))

    original = row['instances']
    if len(original) > len(expected) or any(
            a['bbox_label_3d'] != b['bbox_label_3d'] or
            not np.allclose(a['bbox_3d'], b['bbox_3d'], rtol=0, atol=3e-6)
            for a, b in zip(original, expected)):
        raise ValueError(f'SUN scene {scene} annotations differ from the official v2 prefix')
    missing = expected[len(original):]
    original.extend(missing)
    return len(missing)


def verify_files(record):
    if record.get('ldmr_semantic_space') != 'sunrgbd40_boxes':
        raise ValueError('SUN records require explicit box-label semantics')
    path = Path(record['lidar_points']['lidar_path'])
    if not path.stat().st_size or path.stat().st_size % 24:
        raise ValueError('SUN points require complete XYZRGB float32 rows')
    points = np.fromfile(path,np.float32).reshape(-1,6)
    if (not np.isfinite(points).all() or np.any(points[:,3:] < -1e-6)
            or np.any(points[:,3:] > 1+1e-6)):
        raise ValueError('SUN point colors must retain the original [0,1] scale')
    groups = np.fromfile(record['super_pts_path'],np.int64)
    if (groups.shape != (len(points),) or np.any(groups < 0)
            or not np.array_equal(np.unique(groups),np.arange(groups.max()+1))):
        raise ValueError('SUN query groups must be compact and aligned with every point row')
    if not np.array_equal(np.asarray(record['axis_align_matrix']),np.eye(4)):
        raise ValueError('SUN upright-depth geometry must not be realigned')


@lru_cache(maxsize=1)
def _aabb_helper():
    """Use the original SUN helper verbatim for pseudo filtering proxies."""
    path = ROOT/'mmdet3d/datasets/incremental_sunrgbd.py'
    node = next(n for n in ast.parse(path.read_text()).body
                if isinstance(n,ast.FunctionDef) and n.name == '_aabb6_from_centered_depth_boxes')
    scope = {'np':np}
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),scope)
    return scope[node.name]


def centered_aabb(boxes):
    return _aabb_helper()(np.asarray(boxes,np.float32))

"""Resolve original ScanNet class policies without importing either framework."""
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / 'configs/incremental/scannet'
PROTOCOL_CONFIGS = {
    'scannet35_s3_freqorder_15_10_10':
        'tr3d_dynamic_head_s3_15_10_10_pseudo_memory_ld_design2_reviewing.py',
    'scannet35_s5_freqorder':
        'tr3d_dynamic_head_s5_pseudo_memory_ld_design2_reviewing.py',
    'scannet35_s10_freqorder_4444433333':
        'tr3d_dynamic_head_s10_4444433333_pseudo_memory_ld_design2_reviewing.py',
}


def policy_sources(stage_setting='scannet35_s5_freqorder'):
    if stage_setting.startswith('sunrgbd40_'):
        from .sunrgbd import policy_source
        return [policy_source(stage_setting), ROOT/'configs/_base_/class_mappings/sunrgbd_40class_mapping.py']
    try:
        selected = CONFIGS / PROTOCOL_CONFIGS[stage_setting]
    except KeyError:
        raise ValueError('unsupported ScanNet class policy') from None
    return list(dict.fromkeys([
        CONFIGS / 'tr3d_dynamic_head_s5_scene_memory_ld_design2_reviewing.py',
        CONFIGS / PROTOCOL_CONFIGS['scannet35_s5_freqorder'], selected]))


def class_policy(stage_setting='scannet35_s5_freqorder'):
    """Read inherited policy sections, including each protocol's review fractions.

    S3/S10 inherit the S5 scene and pseudo policies and replace reviewing.
    Keep the original files authoritative; no duplicated threshold tables.
    """
    if stage_setting.startswith('sunrgbd40_'):
        from .sunrgbd import policy_sections
        return policy_sections(stage_setting)
    sections = {}
    original_path = sys.path[:]
    try:
        sys.path.insert(0, str(ROOT / 'configs/_base_/class_mappings'))
        for path in policy_sources(stage_setting):
            config = runpy.run_path(str(path))
            for key in ('scene_memory_config', 'pseudo_label_config', 'reviewing'):
                if key in config:
                    sections[key] = config[key]
    finally:
        sys.path[:] = original_path
    return sections

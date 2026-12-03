"""TR3D_OBJ replay on the three-stage scannet split."""
_base_ = "./scannet_s5_tr3d_obj.py"
stage_setting = "scannet35_s3_freqorder_15_10_10"
incremental = dict(stage_setting=stage_setting)

import sys
sys.path.append('configs/_base_/class_mappings')
from scannet_dynamic_head_mappings import get_stage_definitions  # type: ignore

stage_definitions = []
for _sd in get_stage_definitions(strategy='frequency', stage_setting=stage_setting):
    _e = _sd.copy()
    _e['epochs'] = 12
    _e['lr'] = 0.001
    stage_definitions.append(_e)

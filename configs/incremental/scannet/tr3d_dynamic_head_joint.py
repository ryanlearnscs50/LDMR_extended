"""ScanNet35 joint baseline: all classes in one original TR3D training stage.

Uses the same frequency-order labels and full input as the incremental runs.
This is a fresh-training baseline; no reproduced accuracy is claimed.
"""
_base_ = './tr3d_dynamic_head_scannet35_base.py'

stage_setting = 'scannet35_joint_freqorder'
import sys
sys.path.append('configs/_base_/class_mappings')
from scannet_dynamic_head_mappings import get_stage_definitions

stage_definitions = []
for definition in get_stage_definitions(strategy='frequency', stage_setting=stage_setting):
    definition = definition.copy()
    definition.update(epochs=12, lr=0.001)
    stage_definitions.append(definition)

memory_mode = 'none'
use_scene_memory = False
use_object_memory = False
scene_memory_config = None
use_pseudo_labels = False
pseudo_label_config = None
reviewing = dict(enabled=False)

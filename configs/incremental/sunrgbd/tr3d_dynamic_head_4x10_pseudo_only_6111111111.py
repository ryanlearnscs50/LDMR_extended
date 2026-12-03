"""Pseudo-only class baseline using the matching original LDMR stage recipe.

Keeps detector, class split, teacher filtering and stage exposure. Disables
memory and reviewing. Full-run accuracy remains unmeasured.
"""

_base_ = './tr3d_dynamic_head_4x10_pseudo_memory_ld_design2_reviewing_6111111111.py'

memory_mode = 'none'
use_scene_memory = False
use_object_memory = False
scene_memory_config = None
use_pseudo_labels = True
pseudo_label_config = dict(apply_to_memory_scenes=False)
reviewing = dict(enabled=False)

"""Native box-only datasets must not require unused segmentation assets."""
import sys
from pathlib import Path
from types import SimpleNamespace as NS
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'adapters'))
from ldmr_cdcil.preflight import required_mask_fields


def test_box_pipeline_only_requires_superpoints():
    pipeline = NS(transforms=[NS(with_sp_mask_3d=True, with_seg_3d=False,
                                 with_mask_3d=False)])
    assert required_mask_fields(pipeline) == {'super_pts_path'}


def test_segmentation_pipeline_keeps_required_masks():
    pipeline = NS(transforms=[NS(with_sp_mask_3d=True, with_seg_3d=True,
                                 with_mask_3d=True)])
    assert required_mask_fields(pipeline) == {
        'super_pts_path', 'pts_semantic_mask_path', 'pts_instance_mask_path'}

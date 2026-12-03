"""Class protocol expansion must retain the original policy and visibility."""
from argparse import Namespace
from pathlib import Path
import runpy
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'adapters'))
from ldmr_unidet3d.class_policies import class_policy, policy_sources
from ldmr_unidet3d.protocol import ScanNet35Protocol
from ldmr_unidet3d.pseudo import scannet_policy
from ldmr_unidet3d.recipes import apply_reference_recipe
from ldmr_unidet3d.reviewing import review_boundaries


@pytest.mark.parametrize('setting,counts,boundaries', [
    ('scannet35_s3_freqorder_15_10_10', [15, 10, 10], [0, 60, 120, 180]),
    ('scannet35_s5_freqorder', [7]*5, [0, 36, 72, 108, 144, 180]),
    ('scannet35_s10_freqorder_4444433333', [4]*5+[3]*5, [0, 18, 36, 54, 72, 90, 108, 125, 144, 162, 180]),
])
def test_original_policy_exposure_and_visibility(setting, counts, boundaries):
    protocol = ScanNet35Protocol(setting)
    assert [len(s['class_indices']) for s in protocol.stages] == counts
    before = sys.path[:]
    policy = class_policy(setting)
    assert sys.path == before
    args = Namespace(recipe='ldmr', memory_mode='scene', stage_setting=setting,
                     ld_epochs=None, reviewing=False, epochs=12,
                     validation_interval=None, batch_size=8)
    apply_reference_recipe(args)
    assert args.epochs == 180 and args.reviewing and args.pseudo
    assert args.target_mode == 'boxes' and args.validation_interval == 15
    assert review_boundaries(args.epochs, setting) == boundaries
    # Compare against the original segment helper at full reference exposure.
    helper = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                              'tools/incremental_scene/reviewing_ld.py'))
    segments = helper['compute_review_segment_times'](
        stage_epochs=12, repeat_times=15,
        review_fractions=policy['reviewing']['review_fractions'])
    assert segments == [b-a for a, b in zip(boundaries, boundaries[1:])]
    base = runpy.run_path(str(policy_sources(setting)[1]))['pseudo_label_config']
    for stage in range(2, len(counts)+1):
        actual = scannet_policy(stage, setting)
        assert actual['confidence_threshold'] == base['stage_thresholds'][stage]
        assert actual['nms_threshold'] == base['nms_threshold']
        assert set(protocol.visible_classes(stage)).isdisjoint(
            protocol.visible_classes(stage, replay_from_stage=stage-1))
        assert protocol.seen_count(stage-1) == sum(counts[:stage-1])
    with pytest.raises(ValueError, match='later ScanNet stage'):
        scannet_policy(len(counts)+1, setting)


def test_protocol_override_is_part_of_provenance():
    s3 = policy_sources('scannet35_s3_freqorder_15_10_10')
    s10 = policy_sources('scannet35_s10_freqorder_4444433333')
    assert s3[:2] == s10[:2]
    assert s3[-1] != s10[-1]
    assert all(p.is_file() for p in s3+s10)
    with pytest.raises(ValueError, match='unsupported'):
        class_policy('unknown')

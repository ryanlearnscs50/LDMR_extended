"""Keep new baselines matched to the full LDMR exposure and label universe."""
from argparse import Namespace
from pathlib import Path
import sys
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'adapters'))
from ldmr_unidet3d.recipes import apply_reference_recipe
from ldmr_unidet3d.protocol import class_protocol
from ldmr_unidet3d.stage_schedule import stage_epochs

def options(recipe, setting):
    return Namespace(recipe=recipe, stage_setting=setting, memory_mode='none',
                     epochs=12, batch_size=8, validation_interval=None,
                     pseudo=False, reviewing=False, ld_epochs=None, target_mode='masks')

@pytest.mark.parametrize('setting,expected', [
    ('sunrgbd40_s3_20_10_10_freqorder', [75,30,30]),
    ('sunrgbd40_s5_freqorder', [75,30,30,15,15]),
    ('scannet35_s5_freqorder', [180]*5)])
@pytest.mark.parametrize('method', ['fine_tuning','pseudo'])
def test_full_matched_baseline_exposure(method, setting, expected):
    args=options(method,setting); apply_reference_recipe(args)
    assert [stage_epochs(vars(args),s) for s in range(1,len(expected)+1)]==expected
    assert args.pseudo == (method=='pseudo')
    assert args.memory_mode=='none' and not args.reviewing and args.ld_epochs is None
    assert args.target_mode=='boxes' and args.validation_interval==15

def test_sun_joint_retains_exact_all_class_order():
    args=options('joint','sunrgbd40_joint_freqorder'); apply_reference_recipe(args)
    p=class_protocol(args.stage_setting)
    assert len(p.stages)==1 and p.visible_classes(1)==tuple(range(40))
    assert p.names==class_protocol('sunrgbd40_s5_freqorder').names
    assert args.epochs==180 and not args.pseudo
    with pytest.raises(ValueError): p.seen_count(2)

@pytest.mark.parametrize('method',['fine_tuning','pseudo'])
def test_baselines_reject_replay(method):
    args=options(method,'sunrgbd40_s5_freqorder');args.memory_mode='scene'
    with pytest.raises(ValueError): apply_reference_recipe(args)

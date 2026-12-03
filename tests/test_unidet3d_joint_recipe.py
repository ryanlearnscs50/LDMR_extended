"""Joint baseline exposes every class in one stage and has no incremental state."""
from argparse import Namespace
from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'adapters'))
from ldmr_unidet3d.protocol import ScanNet35Protocol
from ldmr_unidet3d.recipes import apply_reference_recipe
from ldmr_unidet3d.sequence import stage_operations,stage_files


def options():
    return Namespace(recipe='joint',memory_mode='none',stage_setting='scannet35_joint_freqorder',
        ld_epochs=None,reviewing=False,pseudo=False,epochs=12,validation_interval=None,batch_size=8,
        target_mode='masks')


def test_joint_recipe_uses_all_classes_and_native_full_exposure(tmp_path):
    args=options();apply_reference_recipe(args)
    protocol=ScanNet35Protocol(args.stage_setting)
    assert len(protocol.stages)==1 and protocol.seen_count(1)==35
    assert protocol.visible_classes(1)==tuple(range(35))
    assert args.epochs==180 and args.validation_interval==15 and args.target_mode=='boxes'
    assert args.pseudo is False and args.reviewing is False and args.ld_epochs is None
    assert stage_operations(1,args.memory_mode,args.pseudo)==['train_infos','val_infos','training']
    files=stage_files(tmp_path,1,180,'none',1)
    assert tmp_path/'training/epoch_180.pth' in files
    assert not any('bank' in p.parts or p.name=='pseudo.json' or 'reviewing' in p.parts for p in files)
    with pytest.raises(ValueError):protocol.seen_count(2)


@pytest.mark.parametrize('change',[dict(memory_mode='scene'),dict(pseudo=True),dict(reviewing=True),
    dict(ld_epochs=[0,180]),dict(stage_setting='scannet35_s5_freqorder')])
def test_joint_recipe_rejects_incremental_settings(change):
    args=options();vars(args).update(change)
    with pytest.raises(ValueError,match='joint recipe'):apply_reference_recipe(args)

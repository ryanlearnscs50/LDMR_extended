import numpy as np
import pytest
from ldmr_cdcil.labels import remap,teacher_to_student,native_to_stage
from ldmr_cdcil.contract import stage_spec,manifest

@pytest.mark.parametrize('stage',range(2,7))
def test_teacher_rows_remap_by_name_after_resort(stage):
    old,new=stage_spec(stage-1)['classes'],stage_spec(stage)['classes']
    actual=teacher_to_student(np.arange(len(old)),stage)
    assert [new[i] for i in actual]==old

@pytest.mark.parametrize('stage',range(1,7))
def test_native_labels_for_every_seen_dataset(stage):
    m=manifest();target=stage_spec(stage)['classes']
    for dataset in m['stage_order'][:stage]:
        names=m['datasets_classes'][dataset]
        mapped=native_to_stage(np.arange(len(names)),dataset,stage)
        assert [target[i] for i in mapped]==names


def test_no_alias_merging_or_unrevealed_labels():
    with pytest.raises(ValueError):remap(np.array([0]),['bookshelf'],['bookcase'])
    with pytest.raises(ValueError):native_to_stage(np.array([0]),'scannetpp',1)
    with pytest.raises(ValueError):teacher_to_student(np.array([999]),2)
    with pytest.raises(ValueError):remap(np.array([.5]),['chair'],['chair'])

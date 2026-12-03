from copy import deepcopy
import pytest
from ldmr_cdcil.stage1_evaluation import summarize


def passes():
    row={'pooled/n_scenes':312,'pooled/n_classes_total':18,'pooled/n_classes_scored':18,
         'scannet/mAP_0.25':.7,'pooled/mAP_0.25':.7,'scannet/mAP_0.50':.5,'pooled/mAP_0.50':.5}
    return [deepcopy(row),deepcopy(row)]


def test_stage1_is_separate_from_final_dataset_result():
    kept,mean=summarize(passes())
    assert len(kept)==2 and mean=={'mAP_0.25':.7,'mAP_0.50':.5}


@pytest.mark.parametrize('change',[{'pooled/n_scenes':1068},{'pooled/n_classes_total':99},
    {'n_missing_scenes':1},{'scannet/mAP_0.25':float('nan')},{'pooled/mAP_0.25':.6}])
def test_stage1_rejects_wrong_population_and_metrics(change):
    rows=passes();rows[0].update(change)
    with pytest.raises(ValueError):summarize(rows)


def test_stage1_requires_both_passes():
    with pytest.raises(ValueError):summarize(passes()[:1])

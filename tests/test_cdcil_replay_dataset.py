from copy import deepcopy
import pytest
from ldmr_cdcil.contexts import replay_context
from ldmr_cdcil.replay_dataset import replay_pipeline


def test_replay_mapping_follows_native_saved_mapping_without_altering_pipeline():
    context = replay_context('scannet', 1, 'revealed')
    pipeline = [dict(type='LoadAnnotations3D_'), dict(type='PointDetClassMappingScanNet'),
                dict(type='RemapToRevealedClasses', dataset='scannet', stage=1), dict(type='RandomFlip3D')]
    original = deepcopy(pipeline)
    result = replay_pipeline(pipeline, context, 3)
    assert result[3] == dict(type='CDCILReplayTargets', context=context, target_stage=3)
    assert result[:3] + result[4:] == original == pipeline


@pytest.mark.parametrize('pipeline', [[], [dict(type='CDCILMergePseudoBoxes')],
    [dict(type='RemapToRevealedClasses', dataset='scannet', stage=2)],
    [dict(type='RemapToRevealedClasses', dataset='scannet', stage=1, label_visibility='new_classes_only')]])
def test_reject_ambiguous_or_filtered_saved_pipeline(pipeline):
    with pytest.raises(ValueError): replay_pipeline(pipeline, replay_context('scannet', 1, 'revealed'), 3)


def test_wrapper_preserves_current_and_never_refetches_replay(monkeypatch):
    from types import SimpleNamespace
    from ldmr_cdcil import replay_dataset as module
    path = '/fixture/scannet/points/one.bin'
    context = replay_context('scannet', 1, 'revealed')
    class Current:
        metainfo = {'classes': ['unchanged']}
        def __len__(self): return 359
        def __getitem__(self, index): return ('current', index)
    class Saved:
        serialize_data = False
        data_list = [0]
        def full_init(self): pass
        def get_data_info(self, index): return dict(lidar_points=dict(lidar_path=path))
        def __getitem__(self, index): raise AssertionError('random native index path used')
        def prepare_data(self, index):
            return dict(data_samples=SimpleNamespace(lidar_path=path))
    current, saved = Current(), Saved()
    monkeypatch.setattr(module.DATASETS, 'build', lambda cfg: current if cfg == {'current': True} else saved)
    template = dict(cdcil_replay_context=context, pipeline=[dict(type='RemapToRevealedClasses', dataset='scannet', stage=1)])
    seats = [dict(lidar_path=path, context=context)]
    pool = module.CDCILReplayDataset({'current': True}, [template], seats, 2)
    assert pool[7] == ('current', 7)
    assert pool[359]['data_samples'].lidar_path == path
    saved.prepare_data = lambda index: None
    with pytest.raises(ValueError, match='rejected or replaced'): pool[359]
    saved.prepare_data = lambda index: dict(data_samples=SimpleNamespace(lidar_path='/fixture/scannet/other.bin'))
    with pytest.raises(ValueError, match='rejected or replaced'): pool[359]
    for bad in [seats + seats, [dict(lidar_path='/absent.bin', context=context)]]:
        with pytest.raises(ValueError): module.CDCILReplayDataset({'current': True}, [template], bad, 2)

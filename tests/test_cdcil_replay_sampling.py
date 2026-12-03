import math
import pytest
from mmengine.dataset import DefaultSampler
from ldmr_cdcil.contract import stage_spec
from ldmr_cdcil import replay_sampling as module


def build(monkeypatch, stage, rank, seats=11, **kwargs):
    monkeypatch.setattr(module, 'get_dist_info', lambda: (rank, 2))
    monkeypatch.setattr('mmengine.dataset.sampler.get_dist_info', lambda: (rank, 2))
    size = stage_spec(stage)['samples_per_epoch']
    sampler = module.CDCILExtraReplaySampler(range(size + seats), stage, size,
                                             [f'seat{i}' for i in range(seats)], **kwargs)
    return sampler


@pytest.mark.parametrize('stage', range(2, 7))
def test_reference_current_batches_and_distributed_memory_coverage(monkeypatch, stage):
    memory = []
    for rank in range(2):
        sampler = build(monkeypatch, stage, rank)
        sampler.set_epoch(7)
        baseline = DefaultSampler(range(sampler.current_size), seed=0, shuffle=True)
        baseline.set_epoch(7)
        indices = list(sampler)
        offset = sampler.replay_total // 2
        assert offset % 4 == 0
        assert indices[offset:] == list(baseline)
        memory += indices[:offset]
        assert len(indices) == len(sampler)
        assert math.ceil(len(indices)/4) == sampler.exposure()['optimizer_steps_per_epoch']
        assert sampler.exposure()['current_steps_per_epoch'] == stage_spec(stage)['steps_per_epoch']
    assert set(memory) == set(range(sampler.current_size, sampler.current_size + 11))


def test_review_changes_only_replay_and_is_reproducible(monkeypatch):
    sampler = build(monkeypatch, 3, 0, replay_draws=800)
    before = list(sampler)
    receipt = sampler.update_review({sid: 1000. if i == 0 else 1.
                                    for i, sid in enumerate(sampler.replay_ids)}, 0)
    after = list(sampler)
    n = sampler.replay_total // 2
    assert before[n:] == after[n:]
    assert after[:n].count(sampler.current_size) > 350
    assert after == list(sampler)
    receipt['weights_by_id']['seat0'] = 0
    assert sampler.review_receipt['weights_by_id']['seat0'] == 1000
    sampler.set_epoch(1)
    assert list(sampler) != after
    assert len(sampler) == len(before)


@pytest.mark.parametrize('weights,k', [({}, 0), ({'seat0': float('nan')}, 0),
    ({'seat0': .9}, 0), ({'seat0': True}, 0), ({'seat0': 1.}, 1)])
def test_reject_bad_review_without_mutation(monkeypatch, weights, k):
    sampler = build(monkeypatch, 2, 0, seats=1)
    before = list(sampler)
    with pytest.raises(ValueError): sampler.update_review(weights, k)
    assert sampler.review_k == -1
    assert list(sampler) == before


def test_reject_wrong_partition_and_single_rank(monkeypatch):
    monkeypatch.setattr(module, 'get_dist_info', lambda: (0, 1))
    with pytest.raises(ValueError, match='two training ranks'):
        module.CDCILExtraReplaySampler(range(360), 2, 359, ['one'])
    monkeypatch.setattr(module, 'get_dist_info', lambda: (0, 2))
    with pytest.raises(ValueError, match='reference current partition'):
        module.CDCILExtraReplaySampler(range(4500), 2, 4493, ['one'])


def test_reject_mismatched_native_seat_order(monkeypatch):
    monkeypatch.setattr(module, 'get_dist_info', lambda: (0, 2))
    class Pool:
        current_size = 359
        replay_ids = ['b', 'a']
        def __len__(self): return 361
    with pytest.raises(ValueError, match='seat order'):
        module.CDCILExtraReplaySampler(Pool(), 2, 359, ['a', 'b'])


def test_global_replay_membership_stays_fixed_between_review_boundaries(monkeypatch):
    from collections import Counter
    def membership(epoch,review=False):
        rows=[]
        for rank in (0,1):
            sampler=build(monkeypatch,3,rank,replay_draws=80)
            if review:sampler.update_review({sid:float(i+1) for i,sid in enumerate(sampler.replay_ids)},0)
            sampler.set_epoch(epoch)
            rows+=list(sampler)[:sampler.replay_total//2]
        return Counter(rows)
    assert membership(0)==membership(1)==membership(10)
    assert membership(0,True)==membership(1,True)==membership(10,True)
    assert membership(0)!=membership(0,True)

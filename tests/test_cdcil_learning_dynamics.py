import numpy as np
import pytest
from ldmr_cdcil.contract import ORDER, manifest, stage_spec
from ldmr_cdcil.contexts import prediction_context, replay_context
from ldmr_cdcil.learning_dynamics import measurement_inputs, scoring_protocol


@pytest.mark.parametrize('stage', range(1, 7))
def test_all_saved_domains_keep_exact_names_across_head_reordering(stage):
    protocol = scoring_protocol()
    names = stage_spec(stage)['classes']
    pred = dict(boxes=np.ones((len(names), 6)), labels=np.arange(len(names)), scores=np.ones(len(names)))
    for saved in range(1, stage + 1):
        domain = ORDER[saved - 1]
        native = manifest()['datasets_classes'][domain]
        for space in ('native', 'revealed'):
            ctx = replay_context(domain, saved, space)
            targets = np.array([ctx['source_classes'].index(n) for n in native])
            boxes = np.ones((len(targets), 7))
            actual, gt, labels = measurement_inputs(pred, prediction_context(stage, [domain]),
                                                   boxes, targets, ctx, stage)
            assert [protocol.global_classes[i] for i in actual['labels']] == names
            assert [protocol.global_classes[i] for i in labels] == native
            np.testing.assert_array_equal(gt, boxes)
            assert not np.shares_memory(gt, boxes)


def test_reject_old_prediction_stage_and_out_of_domain_targets():
    ctx = replay_context('scannet', 1)
    pred = dict(boxes=np.ones((1, 6)), labels=np.array([0]), scores=np.ones(1))
    with pytest.raises(ValueError, match='measured student stage'):
        measurement_inputs(pred, prediction_context(1, ['scannet']), np.ones((1,6)), np.array([0]), ctx, 2)
    ctx = replay_context('arkitscenes', 2, 'revealed')
    absent = next(n for n in ctx['source_classes'] if n not in manifest()['datasets_classes']['arkitscenes'])
    with pytest.raises(ValueError, match='saved visibility'):
        measurement_inputs(pred, prediction_context(2, ['arkitscenes']), np.ones((1,6)),
                           np.array([ctx['source_classes'].index(absent)]), ctx, 2)


def test_reject_forged_or_wrong_arrival_context():
    pred = dict(boxes=np.empty((0, 6)), labels=np.array([], dtype=int), scores=np.array([]))
    ctx = replay_context('scannet', 2)
    with pytest.raises(ValueError, match='arrival stage'):
        measurement_inputs(pred, prediction_context(3, ['scannet']), np.empty((0,6)),
                           np.array([], dtype=int), ctx, 3)
    ctx = replay_context('scannet', 1); ctx['protocol_id'] = 'historical'
    with pytest.raises(ValueError):
        measurement_inputs(pred, prediction_context(3, ['scannet']), np.empty((0,6)),
                           np.array([], dtype=int), ctx, 3)

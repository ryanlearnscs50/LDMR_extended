"""LDMR filtering parity and native/global class semantics."""
import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'adapters'))
from ldmr_unidet3d.dataset_pseudo import select_dataset_pseudo, aabb_envelopes, training_classes, dataset_pseudo_policy, prediction_arrays
from ldmr_unidet3d.pseudo import select_pseudo
from ldmr_unidet3d.dataset_protocol import DatasetIncrementalProtocol, DATASET_ORDER


def test_aabb_filter_pipeline_matches_existing_ldmr_with_ties_and_cap():
    rng=np.random.default_rng(201)
    boxes=np.column_stack((rng.normal(size=(60,3)),rng.uniform(.2,2,size=(60,3))))
    labels=rng.integers(0,4,60)
    scores=rng.choice([.2,.45,.6,.8],60)
    record=dict(boxes=boxes,labels=labels,scores=scores)
    gt=np.array([[0.,0,0,1,1,1]])
    policy=dict(confidence_threshold=.45,nms_threshold=.3,max_pseudo_per_scene=9,pseudo_vs_gt_iou_thr=.25)
    old=select_pseudo(record,gt,4,policy)
    new=select_dataset_pseudo(record,gt,range(4),policy)
    for key in old: np.testing.assert_array_equal(old[key],new[key])


def test_yaw_preserved_while_filtering_uses_envelopes():
    box=np.array([[2.,3,4,2,1,1,np.pi/2]])
    np.testing.assert_allclose(aabb_envelopes(box)[0,3:6],[1,2,1],atol=1e-6)
    result=select_dataset_pseudo(dict(boxes=box,labels=[0],scores=[.9]),np.empty((0,6)),[0],dataset_pseudo_policy(2))
    np.testing.assert_allclose(result['boxes'],box,atol=1e-6)
    with pytest.raises(ValueError): prediction_arrays(dict(boxes=box,labels=[1],scores=[.9]),[0])


def test_training_extensions_keep_native_row_order_and_exclude_future_names():
    p=DatasetIncrementalProtocol({d:['chair',d] for d in DATASET_ORDER})
    assert training_classes(p,2,'arkitscenes')==['chair','arkitscenes','scannet']
    assert training_classes(p,2,'scannet')==['chair','scannet']
    assert dataset_pseudo_policy(6)['confidence_threshold']==.3

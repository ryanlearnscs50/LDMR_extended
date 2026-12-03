"""Reference exporter/scorer parity with nonzero, analytically known AP."""
import copy
import numpy as np
import pytest
import torch
from mmdet3d.structures import DepthInstance3DBoxes
from protocol.export_predictions import IndoorMetricPooledDump
from protocol.score import score_one, build_results, _boxes
from protocol import neutral_format as nf


def fixture(tmp_path, false_positive=False):
    classes=['chair','table']
    metric=IndoorMetricPooledDump(datasets=['scannet','s3dis'],
        datasets_classes=[classes,classes],datasets_canonical_classes=[['table','chair'],classes],
        dump_pred=str(tmp_path/'pred.pkl'),dump_gt=str(tmp_path/'gt.pkl'))
    metric.dataset_meta={'box_type_3d':'depth'}
    results=[]
    for domain,gt_label,pred_label in [('scannet',1,0),('s3dis',1,1)]:
        box=DepthInstance3DBoxes(torch.tensor([[1.,2.,3.,2.,2.,2.]]),box_dim=6,with_yaw=False,origin=(.5,.5,.5))
        pred_box=box.clone()
        labels=[pred_label]; scores=[.9]
        if false_positive and domain=='s3dis':
            # A higher-scored chair in a domain with no chair GT penalizes pooled AP.
            pred_box=DepthInstance3DBoxes(torch.cat([box.tensor,box.tensor+torch.tensor([10,0,0,0,0,0,0])]),box_dim=7,with_yaw=False)
            labels=[1,0];scores=[.9,.99]
        results.append((dict(gt_bboxes_3d=box,gt_labels_3d=np.array([gt_label])),dict(
            bboxes_3d=pred_box,labels_3d=torch.tensor(labels),scores_3d=torch.tensor(scores),dataset=domain,scene='scene')))
    return metric,results


@pytest.mark.parametrize('fp,expected',[(False,1.0),(True,.75)])
def test_export_rescore_matches_direct_and_known_ap(tmp_path,fp,expected):
    metric,results=fixture(tmp_path,fp)
    direct=metric.compute_metrics(copy.deepcopy(results))
    scored=score_one(tmp_path/'gt.pkl',tmp_path/'pred.pkl')
    for key in ('pooled/mAP_0.25','pooled/mAP_0.50'):
        assert direct[key]==pytest.approx(expected)
        assert scored[key]==pytest.approx(direct[key])
    _,restored,_=build_results(tmp_path/'gt.pkl',tmp_path/'pred.pkl')
    for original,loaded in zip(results,restored):
        assert torch.equal(original[0]['gt_bboxes_3d'].tensor,loaded[0]['gt_bboxes_3d'].tensor)
        assert torch.equal(original[1]['bboxes_3d'].tensor,loaded[1]['bboxes_3d'].tensor)


def test_rotated_bottom_center_roundtrip():
    boxes=np.array([[1,2,3,4,5,6,.7]],dtype=np.float32)
    rec=nf.make_record('arkitscenes','scene',boxes,[.9],[0],True)
    restored=_boxes(rec)
    assert restored.with_yaw
    assert np.array_equal(restored.tensor.numpy(),boxes)
    assert restored.gravity_center[0,2].item()==6


@pytest.mark.parametrize('fault',['missing','duplicate','extra','vocabulary'])
def test_bad_scene_or_vocabulary_rejected(tmp_path,fault):
    metric,results=fixture(tmp_path)
    metric.compute_metrics(results)
    header,records=nf.read(tmp_path/'pred.pkl')
    classes=header['classes']
    if fault=='missing': records.pop()
    if fault=='duplicate': records.append(records[0])
    if fault=='extra':
        record=dict(records[0]); record['scene']='unexpected';records.append(record)
    if fault=='vocabulary':classes=list(reversed(classes))
    nf.write(tmp_path/'bad.pkl',records,classes)
    with pytest.raises(AssertionError):build_results(tmp_path/'gt.pkl',tmp_path/'bad.pkl')

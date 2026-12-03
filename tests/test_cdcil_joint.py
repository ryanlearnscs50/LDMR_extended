import os
from copy import deepcopy
import pytest
from ldmr_cdcil.joint_contract import contract,identity,validate_completed
from ldmr_cdcil.contract import PROTOCOL_ID


@pytest.mark.parametrize('detector',['tr3d','unidet3d'])
def test_joint_has_separate_identity_and_full_exposure(detector):
    c=contract(detector)
    assert c['samples_per_epoch']==1800 and c['steps_per_epoch']==225 and c['epochs']==1024
    assert len(c['classes'])==99 and identity(detector)!=PROTOCOL_ID
    m=dict(cdcil_method='joint',cdcil_detector=detector,joint_protocol_id=identity(detector),epoch=1024,iter=230400)
    validate_completed(m,detector)
    for change in (dict(epoch=160),dict(iter=1600),dict(cdcil_method='fine_tuning'),dict(analysis_only=True),dict(initialization_only=True),dict(joint_protocol_id=PROTOCOL_ID)):
        with pytest.raises(ValueError):validate_completed(dict(m,**change),detector)
    with pytest.raises(ValueError):validate_completed(m,'tr3d' if detector=='unidet3d' else 'unidet3d')


def test_joint_loss_excludes_unannotated_negative_gradients():
    import torch
    from ldmr_cdcil.joint_labels import canonical_loss_inputs
    logits=torch.zeros(3,5,requires_grad=True)
    selected,targets=canonical_loss_inputs(logits,torch.tensor([3,1,5]),[3,1])
    assert targets.tolist()==[0,1,2]
    one_hot=torch.zeros_like(selected);one_hot[0,0]=1;one_hot[1,1]=1
    torch.nn.functional.binary_cross_entropy_with_logits(selected,one_hot).backward()
    assert torch.count_nonzero(logits.grad[:,[0,2,4]])==0
    assert torch.count_nonzero(logits.grad[:,[1,3]])==6


@pytest.mark.parametrize('indices,labels',[([1,1],[1]),([1,5],[1]),([1,3],[2]),(None,[1])])
def test_joint_loss_rejects_wrong_dataset_columns(indices,labels):
    import torch
    from ldmr_cdcil.joint_labels import canonical_loss_inputs
    with pytest.raises(ValueError):canonical_loss_inputs(torch.zeros(1,5),torch.tensor(labels),indices)


def test_unidet_joint_preserves_native_model_and_canonical_targets():
    from pathlib import Path
    from ldmr_cdcil.joint_configuration import unidet_config
    from ldmr_cdcil.contract import ORDER
    upstream=Path(os.environ['LDMR_UNIDET3D_UPSTREAM'])
    cfg=unidet_config({d:'/tmp/data/'+d for d in ORDER},upstream,'/tmp/backbone','/tmp/joint')
    from incremental.config_builders import load_joint_cfg
    reference=load_joint_cfg()
    assert cfg.model.type=='CDCILJointUniDet3D'
    native=deepcopy(cfg.model);native.type='UniDet3D'
    assert native==reference.model
    # Native decoder order: ScanNet, S3DIS, MultiScan, 3RScan, ScanNet++, ARKit.
    assert [len(c) for c in cfg.model.decoder.datasets_classes]==[18,5,17,18,84,17]
    actual=deepcopy(cfg.train_dataloader.dataset.datasets)
    expected=deepcopy(reference.train_dataloader.dataset.datasets)
    for entries in (actual,expected):
        for entry in entries:
            entry.pop('data_root');entry.pop('filter_empty_gt',None)
            for transform in entry.pipeline:
                assert transform['type']!='RemapToRevealedClasses'
                if transform['type']=='DatasetReplayS3DISMapping':transform['type']='PointDetClassMappingS3DIS'
    assert actual==expected

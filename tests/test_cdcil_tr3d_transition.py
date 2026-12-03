from collections import OrderedDict
import pytest
import torch
from ldmr_cdcil.tr3d_transition import expand_state_dict,expand_checkpoint,HEAD_W,HEAD_B
from ldmr_cdcil.contract import stage_spec


@pytest.mark.parametrize('stage',range(1,6))
def test_all_transitions_copy_names_preserve_rng_and_sparse_metadata(stage):
    old,new=stage_spec(stage)['classes'],stage_spec(stage+1)['classes']
    state=OrderedDict({HEAD_W:torch.arange(4*len(old),dtype=torch.float32).reshape(4,len(old)),
                      HEAD_B:torch.arange(len(old),dtype=torch.float32).reshape(1,-1),
                      'backbone.kernel':torch.ones(2,3)})
    state._metadata={'backbone':{'version':2}}
    rng=torch.get_rng_state().clone()
    result=expand_state_dict(state,old,new)
    assert torch.equal(rng,torch.get_rng_state())
    assert result._metadata==state._metadata
    assert result['backbone.kernel'] is state['backbone.kernel']
    assert result[HEAD_W].shape==(4,len(new))
    for j,name in enumerate(old):
        i=new.index(name)
        assert torch.equal(result[HEAD_W][:,i],state[HEAD_W][:,j])
        assert torch.equal(result[HEAD_B][:,i],state[HEAD_B][:,j])
    torch.manual_seed(1234)
    repeated=expand_state_dict(state,old,new)
    assert torch.equal(result[HEAD_W],repeated[HEAD_W])
    if stage==4:assert torch.equal(result[HEAD_W],state[HEAD_W])


def test_tr3d_checkpoint_drops_training_state_even_without_new_classes(tmp_path):
    n=len(stage_spec(4)['classes'])
    state={HEAD_W:torch.ones(4,n),HEAD_B:torch.ones(1,n)}
    source=tmp_path/'old.pth';output=tmp_path/'new.pth'
    torch.save(dict(state_dict=state,optimizer={'old':1},meta={'epoch':160,'iter':999}),source)
    expand_checkpoint(source,4,5,output)
    result=torch.load(output)
    assert set(result)=={'state_dict','meta'} and 'epoch' not in result['meta']
    assert result['meta']['initialization_only']
    with pytest.raises(FileExistsError):expand_checkpoint(source,4,5,output)


def test_tr3d_names_cannot_shrink_or_duplicate():
    state={HEAD_W:torch.ones(4,2),HEAD_B:torch.ones(1,2)}
    for old,new in [(['a','b'],['a']),(['a','a'],['a','b'])]:
        with pytest.raises(ValueError):expand_state_dict(state,old,new)

import sys
from pathlib import Path
from collections import OrderedDict
import pytest
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'adapters'))
from ldmr_cdcil.contract import REFERENCE, stage_spec, validate_checkpoint_metadata
sys.path.insert(0, str(REFERENCE))
from incremental.head_surgery import expand_checkpoint, expand_state_dict, HEAD_W, HEAD_B

@pytest.mark.parametrize('stage', range(2, 7))
def test_transfer_preserves_named_rows_sparse_metadata_and_rng(stage):
    old, new = stage_spec(stage-1)['classes'], stage_spec(stage)['classes']
    sd = OrderedDict([(HEAD_W, torch.arange((len(old)+1)*4).reshape(-1,4).float()),
                      (HEAD_B, torch.arange(len(old)+1).float()),
                      ('backbone.weight', torch.ones(2,3))])
    sd._metadata = {'backbone': {'version': 2}}
    rng = torch.random.get_rng_state().clone()
    result, info = expand_state_dict(sd, old, new)
    assert torch.equal(rng, torch.random.get_rng_state())
    assert result._metadata == sd._metadata
    assert torch.equal(result['backbone.weight'], sd['backbone.weight'])
    for i, name in enumerate(old + ['no_obj']):
        j = (new + ['no_obj']).index(name)
        assert torch.equal(result[HEAD_W][j], sd[HEAD_W][i])
        assert torch.equal(result[HEAD_B][j], sd[HEAD_B][i])
    with torch.random.fork_rng():
        torch.manual_seed(0)
        expected = torch.nn.Linear(4, len(new)+1)
    for name in set(new)-set(old):
        j = new.index(name)
        assert torch.equal(result[HEAD_W][j], expected.weight[j])
    assert info['n_fresh'] == len(set(new)-set(old))
    assert torch.equal(sd[HEAD_B], torch.arange(len(old)+1).float())


def test_expansion_drops_optimizer_and_preserves_serialized_metadata(tmp_path):
    n = stage_spec(4)['head_rows']
    sd = OrderedDict([(HEAD_W, torch.ones(n,4)), (HEAD_B, torch.ones(n))])
    sd._metadata = {'backbone': {'version': 2}}
    src, dst = tmp_path/'src.pth', tmp_path/'dst.pth'
    torch.save(dict(state_dict=sd, optimizer={'state': 'old'}, param_schedulers=[1]), src)
    expand_checkpoint(src, 4, 5, dst)
    ck = torch.load(dst)
    assert 'optimizer' not in ck and 'param_schedulers' not in ck
    assert ck['state_dict']._metadata == sd._metadata
    assert torch.equal(ck['state_dict'][HEAD_W], sd[HEAD_W])

@pytest.mark.parametrize('stage', range(1,7))
def test_actual_distributed_sampler_exposure(stage):
    from mmengine.dataset import DefaultSampler
    spec = stage_spec(stage)
    class Data:
        def __len__(self): return spec['samples_per_epoch']
    # MMEngine sampler pads each rank to ceil(N/world_size).
    from unittest.mock import patch
    with patch('mmengine.dataset.sampler.get_dist_info', return_value=(0,2)):
        sampler = DefaultSampler(Data(), shuffle=True, seed=0)
    loader = torch.utils.data.DataLoader(range(len(Data())), batch_size=4, sampler=sampler)
    assert len(loader) == spec['steps_per_epoch']
    assert len(loader)*spec['epochs'] == spec['optimizer_steps']


def test_historical_checkpoint_rejected():
    with pytest.raises(ValueError):
        validate_checkpoint_metadata({'epoch':180}, 1)


def test_driver_rejects_missing_backbone_without_launch(tmp_path):
    import json
    from unittest.mock import patch
    from ldmr_cdcil.sequence import execute
    (tmp_path/'receipt.json').write_text(json.dumps(dict(
        status='prepared_not_trained', backbone=str(tmp_path/'absent.pth'),
        backbone_sha256=None)))
    with patch('subprocess.run') as launch:
        with pytest.raises(ValueError, match='backbone'):
            execute(tmp_path)
        launch.assert_not_called()


def test_driver_refuses_reexecution(tmp_path):
    import json
    from ldmr_cdcil.sequence import execute
    (tmp_path/'receipt.json').write_text(json.dumps(dict(status='failed')))
    with pytest.raises(ValueError, match='fresh'):
        execute(tmp_path)


@pytest.mark.parametrize('stage', range(1,7))
def test_all_current_labels_preserved_by_name(stage):
    import numpy as np
    from incremental.manifest import get_manifest
    from incremental.transforms import RemapToRevealedClasses
    manifest = get_manifest()
    dataset = manifest.dataset_at(stage)
    canonical = manifest.canonical(dataset)
    transform = RemapToRevealedClasses(dataset,stage,label_visibility='all_current')
    result=transform.transform({'gt_labels_3d':np.arange(len(canonical))})
    assert result['gt_labels_3d'].tolist() == [manifest.revealed(stage).index(n) for n in canonical]
    assert len(result['gt_labels_3d']) == len(canonical)

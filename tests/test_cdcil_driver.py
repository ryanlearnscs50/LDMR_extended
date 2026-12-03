import json
from pathlib import Path
from unittest.mock import patch
import pytest
import torch
from ldmr_cdcil import sequence, evaluation
from ldmr_cdcil.contract import stage_spec, PROTOCOL_ID
from ldmr_cdcil.preflight import sha256


@pytest.fixture(autouse=True)
def fixture_backbone_identity(monkeypatch):
    import hashlib
    from ldmr_cdcil.contract import REFERENCE
    # This module must run independently of test_cdcil_transitions collection.
    monkeypatch.syspath_prepend(str(REFERENCE))
    monkeypatch.setattr(sequence, 'REFERENCE_BACKBONE_SHA256', hashlib.sha256(b'fixture').hexdigest())


def meta(stage):
    spec = stage_spec(stage)
    return dict(cdcil_protocol_id=PROTOCOL_ID, cdcil_stage=stage,
                cdcil_method='fine_tuning', epoch=spec['epochs'], iter=spec['optimizer_steps'])


def prepared(tmp):
    backbone = tmp/'backbone.pth'; backbone.write_bytes(b'fixture')
    receipt = dict(status='prepared_not_trained', backbone=str(backbone), backbone_reference_match=True,
        backbone_sha256=sha256(backbone), upstream=str(tmp), configs={}, source={},
        annotations={}, upstream_source={}, stages=[])
    (tmp/'receipt.json').write_text(json.dumps(receipt))
    return receipt


@pytest.mark.parametrize('shared', [False, True])
def test_six_stage_driver_with_controlled_training(tmp_path, monkeypatch, shared):
    receipt = prepared(tmp_path)
    if shared:
        from ldmr_cdcil import shared_stage1
        donor = tmp_path/'donor.pth'
        torch.save(dict(state_dict={'decoder.outs_cls.2.weight':torch.ones(stage_spec(1)['head_rows'],4),
            'decoder.outs_cls.2.bias':torch.ones(stage_spec(1)['head_rows'])}, meta=meta(1)), donor)
        receipt['shared_stage1'] = {'fixture': True}
        (tmp_path/'receipt.json').write_text(json.dumps(receipt))
        monkeypatch.setattr(shared_stage1, 'adopt', lambda r,o:
            dict(stage=1, checkpoint=str(donor), sha256=sha256(donor)))
    calls = []
    def train(command, **kwargs):
        stage = len(calls)+(2 if shared else 1); calls.append(command)
        work = tmp_path/f'stage{stage}'
        if stage > 1:
            init = torch.load(work/'init_from_prev.pth')
            assert set(init) == {'state_dict', 'meta'}
            assert init['meta']['head_surgery']['seed'] == 0
        sd = {'decoder.outs_cls.2.weight':torch.ones(stage_spec(stage)['head_rows'],4),
              'decoder.outs_cls.2.bias':torch.ones(stage_spec(stage)['head_rows'])}
        torch.save(dict(state_dict=sd, meta=meta(stage), optimizer={'old':True}),
                   work/f"epoch_{stage_spec(stage)['epochs']}.pth")
    with patch('subprocess.run', side_effect=train):
        sequence.execute(tmp_path)
    receipt = json.loads((tmp_path/'receipt.json').read_text())
    assert receipt['status'] == 'training_complete_evaluation_pending'
    assert len(receipt['stages']) == 6 and len(calls) == (5 if shared else 6)
    if shared:
        assert not (tmp_path/'stage1').exists()
    assert all('--nproc_per_node=2' in cmd for cmd in calls)


@pytest.mark.parametrize('group', ['annotations','upstream_source'])
def test_changed_inputs_block_launch(tmp_path, group):
    receipt = prepared(tmp_path)
    asset = tmp_path/'input'; asset.write_text('changed')
    receipt[group] = {str(asset):'wrong_hash'}
    (tmp_path/'receipt.json').write_text(json.dumps(receipt))
    with patch('subprocess.run') as launch:
        with pytest.raises(ValueError, match='changed'):
            sequence.execute(tmp_path)
        launch.assert_not_called()


def test_training_failure_recorded_and_no_next_stage(tmp_path):
    prepared(tmp_path)
    with patch('subprocess.run', side_effect=RuntimeError('fixture failure')) as launch:
        with pytest.raises(RuntimeError): sequence.execute(tmp_path)
        assert launch.call_count == 1
    assert json.loads((tmp_path/'receipt.json').read_text())['status'] == 'failed'


def test_two_pass_localized_evaluation(tmp_path):
    from incremental import eval_stage
    ck = tmp_path/'final.pth'; torch.save(dict(meta=meta(6)),ck)
    class Config:
        def dump(self, path): Path(path).write_text('fixture config')
    blocks = [dict(zip(['pooled/n_scenes','pooled/n_classes_total','pooled/n_classes_scored',
                        'pooled/mAP_0.25','pooled/mAP_0.50'],[1068,99,96,a,b]))
              for a,b in [(0.1,0.04),(0.2,0.08)]]
    from ldmr_cdcil.contract import ORDER
    for index,block in enumerate(blocks):
        for domain in ORDER:
            block.update({f'{domain}/mAP_0.25':.1*(index+1),f'{domain}/mAP_0.50':.04*(index+1)})
    def run(cfg, checkpoint, work, passes, stage):
        assert passes == 2 and stage == 6 and checkpoint == str(ck)
        return blocks
    with patch.object(evaluation, 'evaluation_config', return_value=Config()), patch.object(eval_stage,'run_eval',run):
        result = evaluation.evaluate({},ck,tmp_path/'eval')
    assert result['mean']['pooled/mAP_0.25'] == pytest.approx(.15)
    assert result['reference_binary_gt_parity'] == 'not_verified'
    assert result['dataset_arithmetic_average']['mAP_0.25']==pytest.approx(.15)
    assert set(result['per_dataset_mean'])==set(ORDER)


@pytest.mark.parametrize('change', ['one_pass', 'wrong_population', 'nonfinite', 'waiver'])
def test_final_result_rejects_invalid_evidence(change):
    from ldmr_cdcil.contract import validate_final_result
    block = {'pooled/n_scenes':1068, 'pooled/n_classes_total':99,
             'pooled/n_classes_scored':96, 'pooled/mAP_0.25':.1, 'pooled/mAP_0.50':.05}
    result = dict(protocol_id=PROTOCOL_ID, stage=6, passes=2,
                  evaluation='unified_uniform_pooled', per_pass=[dict(block),dict(block)],
                  mean=dict(block))
    if change == 'one_pass': result['per_pass'].pop()
    if change == 'wrong_population': result['per_pass'][0]['pooled/n_scenes']=1
    if change == 'nonfinite': result['per_pass'][0]['pooled/mAP_0.25']=float('nan')
    if change == 'waiver': result['analysis_only']=True
    with pytest.raises(ValueError): validate_final_result(result)


def test_mutation_between_stages_stops_next_launch(tmp_path):
    receipt = prepared(tmp_path)
    asset = tmp_path/'annotation'; asset.write_text('original')
    receipt['annotations'] = {str(asset):sha256(asset)}
    (tmp_path/'receipt.json').write_text(json.dumps(receipt))
    def train(*args, **kwargs):
        spec = stage_spec(1)
        torch.save(dict(meta=meta(1), state_dict={
            'decoder.outs_cls.2.weight':torch.ones(spec['head_rows'],4)}),
            tmp_path/'stage1/epoch_512.pth')
        asset.write_text('changed')
    with patch('subprocess.run', side_effect=train) as launch:
        with pytest.raises(ValueError, match='annotations changed'): sequence.execute(tmp_path)
        assert launch.call_count == 1
    assert not (tmp_path/'stage2').exists()


@pytest.mark.parametrize('fail', [False, True])
def test_evaluation_receipt_status(tmp_path, fail):
    import sys
    receipt = prepared(tmp_path)
    ck = tmp_path/'final.pth'; ck.write_bytes(b'fixture')
    receipt.update(status='training_complete_evaluation_pending', stages=[{'sha256':sha256(ck)}])
    rp=tmp_path/'receipt.json'; rp.write_text(json.dumps(receipt))
    roots=tmp_path/'roots.json'; roots.write_text('{}')
    argv=['evaluation','--roots-json',str(roots),'--upstream',str(tmp_path),
          '--checkpoint',str(ck),'--output',str(tmp_path/'eval'),'--receipt',str(rp)]
    with patch.object(sys,'argv',argv), patch.object(evaluation,'activate'), patch.object(
            evaluation,'evaluate',side_effect=RuntimeError('test') if fail else None,return_value={}):
        if fail:
            with pytest.raises(RuntimeError): evaluation.main()
        else: evaluation.main()
    assert json.loads(rp.read_text())['status'] == (
        'evaluation_failed' if fail else 'local_evaluation_complete_gt_parity_pending')


@pytest.mark.parametrize('corrupt', [False, True])
def test_runtime_hook_detects_load_mismatch(tmp_path, corrupt):
    from types import SimpleNamespace as NS
    from ldmr_cdcil.hooks import ReferenceCDCILCheckpointHook
    model=torch.nn.Linear(2,3)
    ck=tmp_path/'expanded.pth'; torch.save({'state_dict':model.state_dict()},ck)
    if corrupt:
        with torch.no_grad(): model.weight.add_(1)
    class Loader:
        batch_size=4
        def __len__(self): return 45
    runner=NS(train_dataloader=Loader(),max_epochs=256,model=model,
              cfg=NS(load_from=str(ck)),optim_wrapper=NS(optimizer=NS(state={})))
    with patch('torch.distributed.is_initialized',return_value=True),patch('torch.distributed.get_world_size',return_value=2):
        if corrupt:
            with pytest.raises(ValueError,match='weights changed'):
                ReferenceCDCILCheckpointHook(2).before_train(runner)
        else: ReferenceCDCILCheckpointHook(2).before_train(runner)

"""Shared-base admission and tensor preservation; synthetic weights, never AP."""
from collections import OrderedDict
import os
from copy import deepcopy
import json
import os
from pathlib import Path
import pytest
import torch
from ldmr_cdcil import shared_stage1 as share
from ldmr_cdcil.contract import PROTOCOL_ID, stage_spec
from ldmr_cdcil.preflight import sha256

DETECTOR = os.environ.get('CDCIL_TEST_DETECTOR', 'unidet3d')


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


@pytest.fixture
def donor(tmp_path):
    source = tmp_path/'source'
    config_source = source/'adapters/ldmr_cdcil/configuration.py'
    config_source.parent.mkdir(parents=True)
    config_source.write_text('# fixture training implementation\n')
    base = source/'configs/tr3d/base.py';base.parent.mkdir(parents=True);base.write_text('model = dict(type="fixture")\n')
    work = tmp_path/'donor';work.mkdir()
    config = work/'stage1.py'
    config.write_text('seed = 0\nmodel = dict(type="fixture")\nwork_dir = "donor"\ncdcil = dict(method="fine_tuning")\n')
    inputs = {str(p):sha256(p) for p in (config_source, base, config)}
    upstream = Path(os.environ.get('LDMR_UNIDET3D_UPSTREAM', str(Path(__file__).resolve().parents[2]/'week6_runs/upstream_20261020')))
    r = dict(method='pseudo',seed=0,status='running',stages=[],source_root=str(source),
             upstream=str(upstream),output=str(work),base=str(base))
    if DETECTOR == 'tr3d':
        from ldmr_cdcil.tr3d_pseudo import method_id
        from ldmr_cdcil.tr3d_transition import HEAD_W, HEAD_B
        state = OrderedDict([(HEAD_W,torch.ones(4,18)),(HEAD_B,torch.ones(1,18))])
        r.update(inputs=inputs,configs=[str(config)])
    else:
        from ldmr_cdcil.methods import method_id
        state=OrderedDict([('decoder.outs_cls.2.weight',torch.ones(19,4)),('decoder.outs_cls.2.bias',torch.ones(19))])
        roots = work/'collection_roots.json';write(roots,{})
        r.update(configs={str(config):sha256(config)},annotations={},upstream_source={},
                 source={'configuration.py':sha256(config_source)},method_source={str(config_source):sha256(config_source)},
                 training_source={str(config_source):sha256(config_source),str(base):sha256(base)},
                 root_manifest=str(roots),root_manifest_sha256=sha256(roots))
    state._metadata=OrderedDict([('',{'version':2}),('backbone',{'layout':'RSCK'})])
    checkpoint=work/'stage1/complete.pth';checkpoint.parent.mkdir()
    torch.save(dict(state_dict=state,optimizer={'not_inherited':True},meta=dict(
        cdcil_protocol_id=PROTOCOL_ID,cdcil_stage=1,cdcil_detector=DETECTOR,
        cdcil_method='pseudo',cdcil_method_id=method_id('pseudo'),
        epoch=512,iter=77312,prepared_inputs=inputs)),checkpoint)
    stage=dict(stage=1,checkpoint=str(checkpoint),sha256=sha256(checkpoint),analysis_only=False,
               status='complete',method='pseudo',epoch=512,iter=77312)
    r['stages']=[stage];write(work/'stage1/completion.json',stage);write(work/'receipt.json',r)
    return work/'receipt.json'


def recipient(donor, tmp_path, method='fine_tuning'):
    r=json.loads(donor.read_text());r.update(method=method,status='prepared' if DETECTOR=='tr3d' else 'prepared_not_trained',stages=[])
    path=tmp_path/'recipient.json';write(path,r)
    return path


def test_publish_and_cross_method_adoption_preserves_every_tensor_and_metadata(donor,tmp_path):
    bundle=share.publish(donor,DETECTOR,tmp_path/'bundle')
    target=recipient(donor,tmp_path)
    share.attach(target,bundle['path'])
    stage=share.adopt(json.loads(target.read_text()),tmp_path/'adopted')
    inherited=torch.load(stage['checkpoint'],map_location='cpu')
    original=torch.load(json.loads(donor.read_text())['stages'][0]['checkpoint'],map_location='cpu')
    assert 'optimizer' not in inherited
    assert inherited['meta']['cdcil_method']=='fine_tuning'
    assert inherited['meta']['shared_stage1']['donor_method']=='pseudo'
    assert inherited['state_dict']._metadata==original['state_dict']._metadata
    assert all(torch.equal(v,inherited['state_dict'][k]) for k,v in original['state_dict'].items())
    assert stage['epoch']==512 and stage['iter']==77312
    assert sha256(json.loads(donor.read_text())['stages'][0]['checkpoint'])==stage['shared_stage1']['donor_sha256']


def test_same_method_keeps_original_checkpoint_hash(donor,tmp_path):
    bundle=share.publish(donor,DETECTOR,tmp_path/'bundle')
    target=recipient(donor,tmp_path,'pseudo');share.attach(target,bundle['path'])
    stage=share.adopt(json.loads(target.read_text()),tmp_path/'adopted')
    assert stage['checkpoint']==json.loads(donor.read_text())['stages'][0]['checkpoint']


def test_pseudo_cannot_become_ldmr_without_trajectory(donor,tmp_path):
    bundle=share.publish(donor,DETECTOR,tmp_path/'bundle')
    target=recipient(donor,tmp_path,'ldmr')
    with pytest.raises(ValueError,match='observations and bank'):share.attach(target,bundle['path'])
    assert 'shared_stage1' not in json.loads(target.read_text())


@pytest.mark.parametrize('change',['seed','recipe','source','detector','historical','checkpoint','bundle'])
def test_mismatched_or_changed_donor_rejected(donor,tmp_path,change,monkeypatch):
    bundle=share.publish(donor,DETECTOR,tmp_path/'bundle')
    target=recipient(donor,tmp_path)
    r=json.loads(target.read_text())
    if change=='seed':r['seed']=9;write(target,r)
    if change=='recipe':monkeypatch.setattr(share,'_recipe',lambda *a:{'different':True})
    if change=='source':monkeypatch.setattr(share,'_source_fingerprint',lambda *a:{'different':'hash'})
    if change in ('detector','historical'):
        b=json.loads(Path(bundle['path']).read_text());b['detector' if change=='detector' else 'protocol_id']='wrong';write(Path(bundle['path']),b)
    if change=='checkpoint':Path(r.get('output')) .joinpath('stage1/complete.pth').write_bytes(b'changed')
    if change=='bundle':
        share.attach(target,bundle['path']);Path(bundle['path']).write_text('{}')
        with pytest.raises((ValueError,RuntimeError)):share.adopt(json.loads(target.read_text()),tmp_path/'bad')
    else:
        with pytest.raises((ValueError,RuntimeError)):share.attach(target,bundle['path'])


def test_later_donor_progress_does_not_change_snapshot(donor,tmp_path):
    bundle=share.publish(donor,DETECTOR,tmp_path/'bundle')
    target=recipient(donor,tmp_path)
    r=json.loads(donor.read_text());r['stages'].append({'stage':2});write(donor,r)
    share.attach(target,bundle['path'])
    share.adopt(json.loads(target.read_text()),tmp_path/'adopted')


@pytest.mark.parametrize('status',['failed','diagnostic_complete'])
def test_failed_and_diagnostic_donors_rejected(donor,tmp_path,status):
    r=json.loads(donor.read_text());r['status']=status;write(donor,r)
    with pytest.raises(ValueError):share.publish(donor,DETECTOR,tmp_path/'bad')


def test_partial_stage_is_not_a_completed_donor(donor,tmp_path):
    r=json.loads(donor.read_text());p=Path(r['stages'][0]['checkpoint']);ck=torch.load(p);ck['meta']['iter']=32
    torch.save(ck,p);r['stages'][0]['sha256']=sha256(p);write(donor,r);write(p.parent/'completion.json',r['stages'][0])
    with pytest.raises(ValueError):share.publish(donor,DETECTOR,tmp_path/'bad')


def test_fresh_recipient_required(donor,tmp_path):
    bundle=share.publish(donor,DETECTOR,tmp_path/'bundle')
    with pytest.raises(ValueError,match='fresh recipient'):share.attach(donor,bundle['path'])


@pytest.mark.parametrize('wrong_plan',[False,True])
def test_ld_history_must_bind_to_the_exact_donor_plan(tmp_path,monkeypatch,wrong_plan):
    from ldmr_cdcil import ld_collection,bank,ldmr_sequence
    context=tmp_path/'plan.json';write(context,{'seed':0})
    collection=tmp_path/'collection';write(collection/'context.json',{'online_plan_sha256':'wrong' if wrong_plan else sha256(context)})
    boundary={'fixture':'boundary'}
    bundle=dict(method='ldmr',detector=DETECTOR,seed=0,stage={'stage':1},collection=str(collection),
                collection_sha256='fixture',context={'path':str(context),'sha256':sha256(context)},
                bank={'path':'fixture','sha256':'fixture','final_observation':boundary})
    calls=[]
    monkeypatch.setattr(ld_collection,'load',lambda *a,**kw:calls.append('collection'))
    monkeypatch.setattr(bank,'replay_seats',lambda *a,**kw:calls.append('bank'))
    monkeypatch.setattr(ldmr_sequence,'verify_final_observation',lambda *a,**kw:boundary)
    monkeypatch.setattr(ldmr_sequence,'verify_bank_boundary',lambda *a,**kw:calls.append('boundary'))
    if wrong_plan:
        with pytest.raises(ValueError,match='different LD plan'):share._verify_ld(bundle)
    else:
        share._verify_ld(bundle)
        assert calls==['collection','bank','boundary']

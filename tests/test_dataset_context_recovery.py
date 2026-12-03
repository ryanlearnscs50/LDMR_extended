"""Recovery must prove the original digest without relaxing other audits."""
import json
from pathlib import Path
import sys
sys.path[:0]=[str(Path(__file__).resolve().parents[1]),str(Path(__file__).resolve().parents[1]/'adapters')]
import pytest
from ldmr_unidet3d.dataset_context_recovery import recovery_payload,verify_recovery,reconstructed_digest
from ldmr_unidet3d.dataset_collection import load_dataset_collection
from ldmr_unidet3d.collection import context_digest
from ldmr_unidet3d.sequence import sha256
from test_dataset_bank_state import seal,protocol,records
from ldmr_tr3d.dataset_bank_state import advance_dataset_bank,load_dataset_bank

@pytest.fixture
def legacy(tmp_path):
 p=protocol();rows=records(p,'scannet');d=tmp_path/'collection'
 seal(d,p,1,[(r,1) for r in rows])
 c=json.loads((d/'context.json').read_text())
 c['training_config']={'val_dataloader':{'dataset':{'datasets':[{'metainfo':{
  'label_mapping':{i:i-1 for i in range(18)},'label2cat':{i:str(i) for i in range(18)}}}]}}}
 original=context_digest(c);(d/'context.json').write_text(json.dumps(c))
 complete=json.loads((d/'complete.json').read_text());complete['measurement_sha256']=original
 for name in ('snapshot_0.json','snapshot_1.json'):
  s=json.loads((d/name).read_text());s['measurement_sha256']=original;(d/name).write_text(json.dumps(s))
 for name in complete['artifacts']:complete['artifacts'][name]=sha256(d/name)
 (d/'complete.json').write_text(json.dumps(complete));digest=sha256(d/'complete.json')
 receipt=tmp_path/'recovery.json';receipt.write_text(json.dumps(recovery_payload(d,digest)))
 return p,rows,d,digest,receipt

def test_explicit_recovery_and_original_bank_roundtrip(legacy,tmp_path):
 p,rows,d,digest,receipt=legacy
 kwargs=dict(expected_steps=[0,1],expected_complete_sha256=digest)
 before={str(f):sha256(f) for f in d.iterdir()}
 with pytest.raises(ValueError,match='measurement context'):load_dataset_collection(d,p,1,**kwargs)
 proof=dict(context_recovery=receipt,context_recovery_sha256=sha256(receipt))
 accepted=load_dataset_collection(d,p,1,**kwargs,**proof)
 assert accepted['context_recovery']['receipt_sha256']==sha256(receipt)
 bank=tmp_path/'bank';counts={s:2 for s in range(1,7)}
 advance_dataset_bank(rows,p,1,d,bank,expected_steps=[0,1],collection_sha256=digest,scene_counts=counts,budget=2,**proof)
 restored=load_dataset_bank(bank,p,1,scene_counts=counts,budget=2,seed=200,expected_complete_sha256=sha256(bank/'complete.json'))
 assert len(restored.list_memory_entries())==2
 assert before=={str(f):sha256(f) for f in d.iterdir()}
 receipt.write_text('{}')
 with pytest.raises(ValueError):load_dataset_bank(bank,p,1,scene_counts=counts,budget=2,seed=200,expected_complete_sha256=sha256(bank/'complete.json'))

@pytest.mark.parametrize('mutation',['unbound','receipt','snapshot','checkpoint','source','scores'])
def test_bad_evidence_still_rejected(legacy,mutation):
 p,rows,d,digest,receipt=legacy
 rsha=sha256(receipt)
 if mutation=='receipt':receipt.write_text('{}')
 elif mutation=='unbound':rsha=None
 else:
  file={'snapshot':'snapshot_0.json','checkpoint':'zero.pth','source':'source.py','scores':'scores.json'}[mutation]
  (d/file).write_text('{}')
 with pytest.raises(ValueError):load_dataset_collection(d,p,1,expected_steps=[0,1],expected_complete_sha256=digest,context_recovery=receipt,context_recovery_sha256=rsha)

@pytest.mark.parametrize('mutation',['stage','diagnostic','wrong_map','wrong_digest'])
def test_unsupported_recovery_rejected(legacy,mutation):
 p,rows,d,digest,receipt=legacy;c=json.loads((d/'context.json').read_text())
 if mutation=='stage':c['stage']=2
 elif mutation=='diagnostic':c['diagnostic_scene_limit']=1
 elif mutation=='wrong_map':c['training_config']['val_dataloader']['dataset']['datasets'][0]['metainfo']['label_mapping']['01']=0
 else:c['seats'][0]['scene_id']='tampered'
 (d/'context.json').write_text(json.dumps(c));complete=json.loads((d/'complete.json').read_text())
 complete['artifacts']['context.json']=sha256(d/'context.json');(d/'complete.json').write_text(json.dumps(complete))
 with pytest.raises(ValueError):recovery_payload(d,sha256(d/'complete.json'))

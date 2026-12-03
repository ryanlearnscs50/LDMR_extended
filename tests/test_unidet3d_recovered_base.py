import json
from pathlib import Path
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'adapters'))
from ldmr_unidet3d.recovered_base import validate_commands,compatible_arguments
from ldmr_unidet3d.sequence import sha256
from ldmr_unidet3d.protocol import class_protocol

@pytest.fixture
def recovered(tmp_path):
 args=dict(memory_mode='scene',pseudo=True)
 commands=[dict(label=label,returncode=rc) for label,rc in [('s1_train_infos',0),('s1_val_infos',0),('s1_training',1),('s1_ld_recovery',0),('s1_bank',0)]]
 evidence=tmp_path/'evidence';evidence.write_text('original failed wrapper')
 receipt=dict(schema=1,status='verified_posttraining_recovery',commands=commands,stage_directory='/base',artifact_hashes={'file':'hash'},evidence_sha256={str(evidence):sha256(evidence)})
 path=tmp_path/'receipt.json';path.write_text(json.dumps(receipt))
 state=dict(commands=commands,inherited_stages={'1':'/base'},artifact_hashes={'1':receipt['artifact_hashes']},recovered_base=dict(receipt=str(path),receipt_sha256=sha256(path)))
 return state,args,evidence

def test_original_failure_remains_explicit(recovered):
 state,args,_=recovered;validate_commands(state,args,1)
 assert state['commands'][2]['returncode']==1

@pytest.mark.parametrize('index',[0,1,3,4])
def test_additional_failure_rejected(recovered,index):
 state,args,_=recovered;state['commands'][index]['returncode']=1
 with pytest.raises(ValueError):validate_commands(state,args,1)

def test_laundering_failure_rejected(recovered):
 state,args,_=recovered;state['commands'][2]['returncode']=0
 with pytest.raises(ValueError):validate_commands(state,args,1)

def test_recovery_evidence_mutation_rejected(recovered):
 state,args,evidence=recovered;evidence.write_text('changed')
 with pytest.raises(ValueError):validate_commands(state,args,1)

def test_unmarked_failure_rejected():
 state=dict(commands=[dict(label='s1_'+op,returncode=int(op=='training')) for op in ['train_infos','val_infos','training','bank']])
 with pytest.raises(ValueError):validate_commands(state,dict(memory_mode='scene'),1)

@pytest.mark.parametrize('key,value',[('seed',202),('batch_size',4),('stage_epochs',[180]*5),('pseudo',False)])
def test_recipe_changes_rejected(key,value):
 old=dict(memory_mode='scene',recipe='ldmr',pseudo=True,reviewing=True,seed=201,batch_size=8,stage_epochs=[75,30,30,15,15])
 new=dict(old);new[key]=value
 with pytest.raises(ValueError):compatible_arguments(old,new,class_protocol('sunrgbd40_s5_freqorder'),5)

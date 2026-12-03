"""A recovered prefix retains its failed command and forbids training-source drift."""
import json
from pathlib import Path
import sys
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'adapters'))
from ldmr_unidet3d.recovered_continuation import source_transition, ADDED_MODULE
from ldmr_unidet3d.sequence import continuation, sha256, seal_stage, stage_files, stage_operations
from ldmr_unidet3d.protocol import class_protocol
from ldmr_unidet3d.recovered_base import validate_commands

@pytest.fixture
def source_pair(tmp_path):
 old, new = tmp_path/'old', tmp_path/'new'
 names=['adapters/ldmr_unidet3d/sequence.py', 'adapters/ldmr_unidet3d/host.py', 'adapters/tools/generate_pseudo.py']
 for root in (old,new):
  for name in names:
   p=root/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(name)
 (new/ADDED_MODULE).write_text('new verifier')
 (new/names[0]).write_text('new continuation')
 def hashes(root):return {str(p):sha256(p) for p in root.rglob('*.py')}
 return old,new,hashes

def test_source_migration_only_changes_plumbing(source_pair):
 old,new,hashes=source_pair
 assert source_transition(hashes(old),hashes(new),old,new)==['adapters/ldmr_unidet3d/sequence.py']

@pytest.mark.parametrize('damage',['teacher','detector','extra','missing','external','old_mutation'])
def test_source_migration_rejects_unapproved_changes(source_pair,tmp_path,damage):
 old,new,hashes=source_pair;prior=hashes(old)
 if damage in ('teacher','detector'):
  p=new/('adapters/tools/generate_pseudo.py' if damage=='teacher' else 'adapters/ldmr_unidet3d/host.py');p.write_text('changed computation')
 elif damage=='extra':(new/'extra.py').write_text('unexpected')
 elif damage=='missing':(new/'adapters/ldmr_unidet3d/host.py').unlink()
 elif damage=='old_mutation':(old/'adapters/ldmr_unidet3d/host.py').write_text('mutated historical source')
 current=hashes(new)
 if damage=='external':
  external=tmp_path/'external.py';external.write_text('old');prior[str(external)]=sha256(external)
 with pytest.raises(ValueError):source_transition(prior,current,old,new)

@pytest.fixture
def stopped(tmp_path):
 protocol=class_protocol('sunrgbd40_s5_freqorder')
 args=dict(host_python='/host/python',ldmr_python='/legacy/python',upstream_root='/upstream',train_info='/train',val_info='/val',stage_setting=protocol.stage_setting,memory_mode='scene',epochs=1,seed=201,batch_size=8,workers=2,scene_budget=528,objects_per_class=20,max_objects=1000,pseudo=True,target_mode='boxes')
 base=tmp_path/'base';run=tmp_path/'run';run.mkdir()
 for stage,folder in [(1,base),(2,run/'stage_2')]:
  for p in stage_files(folder,stage,1,'scene',5,True):p.parent.mkdir(parents=True,exist_ok=True);p.write_text('artifact')
 source=tmp_path/'source.py';source.write_text('original')
 inp=tmp_path/'input';inp.write_text('input')
 sources={str(source):sha256(source)};inputs={str(inp):sha256(inp)}
 commands=[dict(label='s1_'+op,returncode=int(op=='training')) for op in ['train_infos','val_infos','training','ld_recovery','bank']]
 evidence=tmp_path/'evidence';evidence.write_text('wrapper failed after checkpoint')
 artifacts={'1':seal_stage(base,1,1,'scene',5,True),'2':seal_stage(run/'stage_2',2,1,'scene',5,True)}
 receipt=dict(schema=1,status='verified_posttraining_recovery',commands=commands,stage_directory=str(base),artifact_hashes=artifacts['1'],evidence_sha256={str(evidence):sha256(evidence)},training_sources=sources,recovery_sources=sources,inputs=inputs)
 rp=tmp_path/'receipt.json';rp.write_text(json.dumps(receipt))
 commands=commands+[dict(label='s2_'+op,returncode=0) for op in stage_operations(2,'scene',True)]+[dict(label='s3_pseudo',returncode=1)]
 status=dict(status='failed',protocol_id=protocol.identity,memory_mode='scene',completed_stages=[1,2],commands=commands,inherited_stages={'1':str(base)},artifact_hashes=artifacts,recovered_base=dict(receipt=str(rp),receipt_sha256=sha256(rp),branch_sources=sources))
 for name,value in [('status',status),('arguments',args),('source_hashes',sources),('input_hashes',inputs)]: (run/(name+'.json')).write_text(json.dumps(value))
 return run,args,sources,inputs,protocol

def test_inherit_recovered_base_and_completed_stage2_read_only(stopped):
 run,args,*_=stopped
 before={str(p):p.read_bytes() for p in run.parent.rglob('*') if p.is_file()}
 result=continuation(*stopped,last_stage=5)
 assert result['completed_stages']==[1,2]
 assert result['commands'][2]['returncode']==1
 assert result['inherited_stages']['2']==str(run/'stage_2')
 assert result['recovered_base']==json.loads((run/'status.json').read_text())['recovered_base']
 validate_commands(result,args,2)
 assert before=={str(p):p.read_bytes() for p in run.parent.rglob('*') if p.is_file()}

@pytest.mark.parametrize('damage',['launder','stage2_failure','stage2_artifact','receipt','source','future_inherited'])
def test_recovered_prefix_stays_strict(stopped,damage):
 run,*_=stopped;s=json.loads((run/'status.json').read_text())
 if damage=='launder':s['commands'][2]['returncode']=0
 elif damage=='stage2_failure':s['commands'][5]['returncode']=1
 elif damage=='stage2_artifact':(run/'stage_2/training/epoch_1.pth').write_text('corrupt')
 elif damage=='receipt':Path(s['recovered_base']['receipt']).write_text('{}')
 elif damage=='source':Path(next(iter(stopped[2]))).write_text('changed')
 elif damage=='future_inherited':s['inherited_stages']['3']='/unverified'
 (run/'status.json').write_text(json.dumps(s))
 with pytest.raises(ValueError):continuation(*stopped,last_stage=5)

@pytest.fixture
def migration_receipt(source_pair,tmp_path):
 old,new,hashes=source_pair
 for root in (old,new):
  p=root/'adapters/tools/run_sequence.py';p.write_text('sequence CLI')
 previous=tmp_path/'previous';previous.mkdir()
 values={'source_hashes':hashes(old),'arguments':{},'status':{'status':'failed'},'input_hashes':{}}
 for name,value in values.items():(previous/(name+'.json')).write_text(json.dumps(value))
 receipt=dict(schema=1,kind='sun_recovered_prefix',previous_run=str(previous),old_source_root=str(old),new_source_root=str(new),old_sources=hashes(old),new_sources=hashes(new),evidence={str(previous/(n+'.json')):sha256(previous/(n+'.json')) for n in values})
 path=tmp_path/'migration.json';path.write_text(json.dumps(receipt))
 return path,dict(receipt=str(path),receipt_sha256=sha256(path)),receipt

def test_migration_receipt_binds_stopped_evidence_and_both_sources(migration_receipt):
 from ldmr_unidet3d.recovered_continuation import verify_recovered_continuation
 path,provenance,receipt=migration_receipt
 assert verify_recovered_continuation(provenance)==receipt

@pytest.mark.parametrize('damage',['digest','predecessor','missing_evidence','old_root','old_map','teacher'])
def test_migration_receipt_rejects_changes(migration_receipt,damage):
 from ldmr_unidet3d.recovered_continuation import verify_recovered_continuation
 path,provenance,receipt=migration_receipt
 if damage=='digest':provenance['receipt_sha256']='0'*64
 elif damage=='predecessor':(Path(receipt['previous_run'])/'status.json').write_text('{}')
 elif damage=='teacher':(Path(receipt['new_source_root'])/'adapters/tools/generate_pseudo.py').write_text('changed')
 else:
  if damage=='missing_evidence':receipt['evidence'].pop(next(iter(receipt['evidence'])))
  elif damage=='old_root':receipt['old_source_root']=str(Path(receipt['old_source_root']).parent)
  elif damage=='old_map':receipt['old_sources']={}
  path.write_text(json.dumps(receipt));provenance['receipt_sha256']=sha256(path)
 with pytest.raises(ValueError):verify_recovered_continuation(provenance)

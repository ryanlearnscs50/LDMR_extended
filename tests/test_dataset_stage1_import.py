"""Source compatibility and imported-stage orchestration without GPU work."""
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'adapters'))
import pytest
from ldmr_unidet3d.dataset_stage1_import import source_compatibility
from ldmr_unidet3d.sequence import sha256
from ldmr_unidet3d.dataset_ldmr_sequence import run_stages,audit_sequence,operations
from test_dataset_ldmr_sequence import fixture,write


def test_source_guard_preserves_detector_and_exact_normalization(tmp_path):
 old=tmp_path/'old';new=tmp_path/'new'
 names=['adapters/ldmr_unidet3d/dataset_online.py','adapters/ldmr_unidet3d/host.py','adapters/tools/run_dataset_ldmr_sequence.py']
 for root in (old,new):
  for name in names:
   p=root/name;p.parent.mkdir(parents=True,exist_ok=True)
   p.write_text("from .collection import context_digest\n        self.context['training_config'] = runner.cfg.to_dict()\n" if 'dataset_online' in name else '# original\n')
 old_hash={str(old/n):sha256(old/n) for n in names}
 def current():return {str(new/n):sha256(new/n) for n in names}
 assert source_compatibility(old_hash,old,current(),new)==[]
 p=new/names[0];p.write_text(p.read_text().replace('from .collection import context_digest\n','from .collection import context_digest\nfrom .dataset_collection import persisted_measurement_context\n').replace("        self.context['training_config'] = runner.cfg.to_dict()\n","        self.context['training_config'] = runner.cfg.to_dict()\n        self.context = persisted_measurement_context(self.context)\n"))
 assert source_compatibility(old_hash,old,current(),new)==[names[0]]
 p.write_text(p.read_text()+'# another edit\n')
 with pytest.raises(ValueError,match='exceeds'):source_compatibility(old_hash,old,current(),new)
 p.write_text((old/names[0]).read_text());(new/names[1]).write_text('# changed model')
 with pytest.raises(ValueError,match='training source'):source_compatibility(old_hash,old,current(),new)


def test_missing_and_external_sources_rejected(tmp_path):
 old=tmp_path/'old';new=tmp_path/'new'
 with pytest.raises(ValueError,match='missing'):source_compatibility({str(old/'model.py'):'a'},old,{},new)
 with pytest.raises(ValueError,match='external'):source_compatibility({'/upstream/model.py':'a'},old,{'/upstream/model.py':'b'},new)


def imported_fixture(tmp_path,monkeypatch):
 root,settings,state,calls,execute,completed=fixture(tmp_path)
 class StopAfterBase(Exception):pass
 def stop(stage,artifacts,metrics):
  completed(stage,artifacts,metrics)
  if stage==1:raise StopAfterBase()
 with pytest.raises(StopAfterBase):run_stages(settings,execute,stop)
 descriptor=dict(stage_directory=str(root/'stage_1_scannet'),bank_directory=str(root/'bank_1'),
   acceptance=str(root/'stage_1_scannet/acceptance.json'),artifact_hashes=state['artifact_hashes']['1'])
 (root/'empty_replay.json').unlink()
 state.update(commands=[],completed_stages=[],artifact_hashes={},final_metrics={},imported_stage1=descriptor)
 calls.clear();settings.update(import_stage1='/fixture/recovery.json',import_stage1_sha256='fixture')
 write(root/'arguments.json',settings)
 # This fixture tests orchestration only. Receipt/source verification has its
 # own tests and a real full-data preflight before any launch.
 monkeypatch.setattr('ldmr_unidet3d.dataset_stage1_import.prepare_stage1_import',lambda *a:descriptor)
 return root,settings,state,calls,execute,completed,descriptor


def test_import_skips_base_and_keeps_all_remaining_operations(tmp_path,monkeypatch):
 root,settings,state,calls,execute,completed,descriptor=imported_fixture(tmp_path,monkeypatch)
 run_stages(settings,execute,completed,imported_stage1=descriptor)
 assert [(s,k) for s,k,_ in calls]==[(s,k) for s in range(2,7) for k in operations(s)]
 assert state['completed_stages']==[1,2,3,4,5,6]
 state['status']='complete';write(root/'status.json',state)
 assert audit_sequence(root)['imported_stage1']==descriptor
 state['commands'].pop();write(root/'status.json',state)
 with pytest.raises(ValueError,match='ordered successful'):audit_sequence(root)


def test_missing_descriptor_never_retrains_base(tmp_path,monkeypatch):
 root,settings,state,calls,execute,completed,descriptor=imported_fixture(tmp_path,monkeypatch)
 with pytest.raises(ValueError,match='not verified'):run_stages(settings,execute,completed)
 assert calls==[]


def test_changed_import_descriptor_rejected(tmp_path,monkeypatch):
 root,settings,state,calls,execute,completed,descriptor=imported_fixture(tmp_path,monkeypatch)
 with pytest.raises(ValueError,match='descriptor changed'):run_stages(settings,execute,completed,imported_stage1=dict(descriptor,bank_directory='/other'))
 assert calls==[]

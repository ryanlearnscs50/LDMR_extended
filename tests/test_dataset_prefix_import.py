"""Two-stage recovery must retain the failed history and skip all accepted work."""
import json
from pathlib import Path
import sys
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'adapters'))
from ldmr_unidet3d.dataset_ldmr_sequence import run_stages, audit_sequence, operations
from test_dataset_ldmr_sequence import fixture, write


def prefix_fixture(tmp_path):
    root, settings, state, calls, execute, completed = fixture(tmp_path)
    class Stop(Exception): pass
    def stop(s, a, m):
        completed(s, a, m)
        if s == 2: raise Stop()
    with pytest.raises(Stop): run_stages(settings, execute, stop)
    state['status'] = 'failed'
    state['commands'] += [dict(stage=3, kind=k, returncode=1 if k=='train' else 0)
                          for k in ('teacher','prepare','context','train')]
    write(root/'status.json',state)
    return root, settings, state, calls, execute, completed


def test_prefix_audit_is_not_full_result(tmp_path):
    root, settings, state, *_ = prefix_fixture(tmp_path)
    assert audit_sequence(root, accepted_prefix=2)['status'] == 'prefix_passed'
    with pytest.raises(ValueError, match='incomplete'): audit_sequence(root)
    state['commands'][-1]['returncode'] = 0
    write(root/'status.json',state)
    with pytest.raises(ValueError, match='failed stage-three'): audit_sequence(root, accepted_prefix=2)


@pytest.mark.parametrize('mutation',['artifact','bank_chain','missing_command'])
def test_prefix_rejects_changed_evidence(tmp_path, mutation):
    root, settings, state, *_ = prefix_fixture(tmp_path)
    if mutation == 'artifact': (root/'stage_2_arkitscenes/epoch_4.pth').write_text('changed')
    elif mutation == 'bank_chain': (root/'bank_2/complete.json').write_text('{}')
    else: state['commands'].pop(0);write(root/'status.json',state)
    with pytest.raises((ValueError,RuntimeError)): audit_sequence(root, accepted_prefix=2)


def test_import_skips_two_stages_and_seals_full_sequence(tmp_path,monkeypatch):
    root,settings,state,calls,execute,completed=prefix_fixture(tmp_path)
    descriptor=dict(original_run=str(root),stages={})
    for n,domain in [(1,'scannet'),(2,'arkitscenes')]:
        descriptor['stages'][str(n)]=dict(stage_directory=str(root/f'stage_{n}_{domain}'),
            bank_directory=str(root/f'bank_{n}'),acceptance=str(root/f'stage_{n}_{domain}/acceptance.json'),
            artifact_hashes=state['artifact_hashes'][str(n)])
    monkeypatch.setattr('ldmr_unidet3d.dataset_prefix_import.prepare_prefix_import',lambda *a:descriptor)
    (root/'empty_replay.json').unlink()
    state.update(commands=[],completed_stages=[],artifact_hashes={},final_metrics={},imported_prefix=descriptor)
    settings.update(import_prefix='/fixture/prefix.json',import_prefix_sha256='fixture')
    write(root/'arguments.json',settings);calls.clear()
    run_stages(settings,execute,completed,imported_prefix=descriptor)
    assert [(s,k) for s,k,_ in calls]==[(s,k) for s in range(3,7) for k in operations(s)]
    state['status']='complete';write(root/'status.json',state)
    assert audit_sequence(root)['imported_prefix']==descriptor


def test_missing_prefix_descriptor_fails_before_commands(tmp_path):
    root,settings,state,calls,execute,completed=fixture(tmp_path)
    settings['import_prefix']='/fixture/prefix.json'
    with pytest.raises(ValueError,match='not verified'):run_stages(settings,execute,completed)
    assert not calls

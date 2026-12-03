"""CPU orchestration fixtures; no detector predictions or accuracy evidence."""
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'adapters'))
from ldmr_unidet3d.dataset_protocol import DATASET_ORDER
from ldmr_unidet3d.dataset_ldmr_sequence import run_stages, audit_sequence, operations
from ldmr_unidet3d.sequence import sha256


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def fixture(tmp_path, fault=None):
    root = tmp_path / 'run'
    root.mkdir()
    settings = dict(work_dir=str(root),tools='/fixture/tools',host_python='/native/python',
        legacy_python='/legacy/python',upstream_root='/upstream',roots_json='/roots.json',
        exports_json='/exports.json',diagnostic_scene_limit=2,epochs=4,batch_size=1,
        workers=0,budget=12,seed=200)
    source = tmp_path / 'source.py'
    source.write_text('# fixture source')
    for name in ('source_hashes','input_hashes'):
        write(root / (name+'.json'),{str(source):sha256(source)})
    write(root / 'arguments.json',settings)
    state = dict(status='running',method='ldmr',commands=[],completed_stages=[],
        artifact_hashes={},final_metrics={})
    calls = []

    def execute(argv, stage, kind):
        calls.append((stage, kind, argv))
        if fault == (stage, kind):
            raise RuntimeError('fixture child failed')
        state['commands'].append(dict(stage=stage,kind=kind,returncode=0,argv=argv))
        output = root / f'stage_{stage}_{DATASET_ORDER[stage-1]}'
        def arg(key):
            return argv[argv.index('--'+key)+1]
        if kind == 'teacher':
            assert argv[0] == '/native/python'
            previous = root / f'stage_{stage-1}_{DATASET_ORDER[stage-2]}'
            assert arg('checkpoint') == str(previous / 'epoch_4.pth')
            assert arg('teacher-config') == str(previous / 'resolved_stage.py')
            write(Path(arg('output')),dict(scope='fixture pseudo artifact'))
        elif kind == 'prepare':
            write(Path(arg('output')),dict(scope='fixture seed config'))
        elif kind == 'context':
            write(Path(arg('output')) / 'context.json',dict(scope='fixture context'))
            replay = Path(arg('replay-seats'))
            assert replay == (root / f'bank_{stage-1}/replay_seats.json' if stage > 1
                              else root / 'empty_replay.json')
        elif kind == 'train':
            assert sha256(arg('context')) == arg('context-sha256')
            protocol = dict(method='ldmr',stage=stage,diagnostic_scene_limit=2,protocol_id='fixture-protocol',
                seen_datasets=list(DATASET_ORDER[:stage]))
            for name in ('epoch_4.pth','resolved_stage.py','provenance.json','dataset_ld/complete.json'):
                write(output / name,dict(scope='fixture artifact',stage=stage))
            write(output / 'final_metrics.json',dict(scope='diagnostic',protocol=protocol))
            if stage > 1:
                write(output / 'loaded_initialization.json',dict(scope='fixture receipt'))
        elif kind == 'audit':
            write(Path(arg('output')),dict(status='passed',stage=stage,steps=[0,1,2,3,4],
                checkpoint_sha256=sha256(output / 'epoch_4.pth'),
                collection_complete_sha256=sha256(output / 'dataset_ld/complete.json')))
        elif kind == 'bank':
            assert argv[0] == '/legacy/python'
            bank = Path(arg('output'))
            assert arg('collection-sha256') == sha256(output / 'dataset_ld/complete.json')
            previous = None
            if stage > 1:
                previous = sha256(root / f'bank_{stage-1}/complete.json')
                assert arg('previous-sha256') == previous
            for name in ('bank.pkl','replay_seats.json','scores.json'):
                write(bank / name,dict(scope='fixture bank artifact',stage=stage))
            write(bank / 'complete.json',dict(status='complete',stage=stage,
                context=dict(diagnostic=True,budget=12,seed=200,protocol_id='fixture-protocol'),
                expected_steps=[0,1,2,3,4],previous_complete_sha256=previous,
                collection_complete_sha256=sha256(output / 'dataset_ld/complete.json'),
                artifacts={n:sha256(bank / n) for n in ('bank.pkl','replay_seats.json','scores.json')}))

    def completed(stage, artifacts, metrics):
        state['completed_stages'].append(stage)
        state['artifact_hashes'][str(stage)] = artifacts
        state['final_metrics'][str(stage)] = metrics

    return root,settings,state,calls,execute,completed


def finish(tmp_path):
    root,settings,state,calls,execute,completed = fixture(tmp_path)
    run_stages(settings,execute,completed)
    state['status'] = 'complete'
    write(root / 'status.json',state)
    return root,state,calls


def test_all_six_stages_use_correct_teacher_bank_runtime_and_seal(tmp_path):
    root,state,calls = finish(tmp_path)
    assert [(s,k) for s,k,_ in calls] == [(s,k) for s in range(1,7) for k in operations(s)]
    assert state['completed_stages'] == list(range(1,7))
    report = audit_sequence(root)
    assert report['status'] == 'passed'
    assert report['diagnostic_scene_limit'] == 2
    assert len(report['final_metrics']['protocol']['seen_datasets']) == 6


@pytest.mark.parametrize('fault',[(s,k) for s in range(1,7) for k in operations(s)])
def test_failed_child_stops_without_advancing_stage(tmp_path,fault):
    _,settings,state,calls,execute,completed = fixture(tmp_path,fault)
    with pytest.raises(RuntimeError,match='child failed'):
        run_stages(settings,execute,completed)
    assert calls[-1][:2] == fault
    assert state['completed_stages'] == list(range(1,fault[0]))


@pytest.mark.parametrize('damage',['artifact','source','missing_seal','bank_chain','commands','full_scope'])
def test_final_audit_rejects_changed_or_incomplete_chain(tmp_path,damage):
    root,state,_ = finish(tmp_path)
    if damage == 'artifact':
        (root / 'stage_2_arkitscenes/dataset_ld/complete.json').write_text('changed')
    elif damage == 'source':
        (tmp_path / 'source.py').write_text('changed')
    elif damage == 'missing_seal':
        state['artifact_hashes']['2'].pop(str(root / 'stage_2_arkitscenes/loaded_initialization.json'))
    elif damage == 'bank_chain':
        path = root / 'bank_2/complete.json'
        value = json.loads(path.read_text())
        value['previous_complete_sha256'] = '0'*64
        write(path,value)
        state['artifact_hashes']['2'][str(path)] = sha256(path)
    elif damage == 'commands':
        state['commands'].pop()
    elif damage == 'full_scope':
        path = root / 'arguments.json'
        value = json.loads(path.read_text())
        value['diagnostic_scene_limit'] = 0
        write(path,value)
    write(root / 'status.json',state)
    with pytest.raises(ValueError):
        audit_sequence(root)


def test_prior_bank_change_is_detected_before_next_teacher(tmp_path):
    root,settings,state,calls,execute,completed = fixture(tmp_path)
    def corrupt_after_accepting(stage,artifacts,metrics):
        completed(stage,artifacts,metrics)
        (root / f'bank_{stage}/replay_seats.json').write_text('changed')
    with pytest.raises(ValueError,match='accepted LDMR stage'):
        run_stages(settings,execute,corrupt_after_accepting)
    assert calls[-1][:2] == (1,'bank')
    assert state['completed_stages'] == [1]


def test_plan_only_preserves_venv_interpreter_symlinks_and_starts_no_commands(tmp_path):
    import pickle
    import subprocess
    from ldmr_unidet3d.dataset_protocol import DatasetIncrementalProtocol
    protocol = DatasetIncrementalProtocol({d:['chair',d] for d in DATASET_ORDER})
    roots, exports = {}, {}
    annotation = tmp_path / 'annotation.pkl'
    annotation.write_bytes(b'fixture annotation identity')
    for domain in DATASET_ORDER:
        path = tmp_path / domain
        path.mkdir()
        roots[domain] = str(path)
        exports[domain] = {}
        for split in ('train','val'):
            export = path / (split+'.pkl')
            export.write_bytes(pickle.dumps(dict(dataset=domain,split=split,
                protocol_id=protocol.identity,global_classes=protocol.global_classes,
                dataset_classes=protocol.classes,annotations_sha256={str(annotation):sha256(annotation)})))
            exports[domain][split] = str(export)
    write(tmp_path / 'roots.json',roots)
    write(tmp_path / 'exports.json',exports)
    upstream = tmp_path / 'upstream'
    (upstream / 'configs').mkdir(parents=True)
    (upstream / 'configs/unidet3d_1xb8_scannet_s3dis_multiscan_3rscan_scannetpp_arkitscenes.py').write_text('# fixture config')
    interpreter = tmp_path / 'fixture_venv/bin/python'
    interpreter.parent.mkdir(parents=True)
    interpreter.symlink_to(sys.executable)
    tools = Path(__file__).resolve().parents[1] / 'adapters/tools'
    output = tmp_path / 'plan'
    command = [sys.executable,str(tools / 'run_dataset_ldmr_sequence.py'),
        '--host-python',str(interpreter),'--legacy-python',str(interpreter),
        '--upstream-root',str(upstream),'--roots-json',str(tmp_path / 'roots.json'),
        '--exports-json',str(tmp_path / 'exports.json'),'--work-dir',str(output),
        '--diagnostic-scene-limit','2','--plan-only']
    subprocess.run(command,check=True,capture_output=True,text=True)
    settings = json.loads((output / 'arguments.json').read_text())
    assert settings['host_python'] == str(interpreter)
    assert settings['legacy_python'] == str(interpreter)
    assert len(json.loads((output / 'plan.json').read_text())['operations']) == 6
    assert not (output / 'status.json').exists()
    assert not (output / 'empty_replay.json').exists()
    result = subprocess.run(command,capture_output=True,text=True)
    assert result.returncode != 0 and 'work directory exists' in result.stderr

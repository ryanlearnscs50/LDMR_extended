"""Receipt contracts only; fabricated audit fixtures are not detector evidence."""
import json
from pathlib import Path
import pickle
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'adapters'))
from ldmr_unidet3d.class_results import describe, validate_result, validate_table_cell
from ldmr_unidet3d.data import stage_records
from ldmr_unidet3d.protocol import ScanNet35Protocol
from ldmr_unidet3d.reviewing import review_boundaries
from ldmr_unidet3d.sequence import sha256, stage_operations


def fixture_run(root, setting, method, *, ap50=.25):
    protocol = ScanNet35Protocol(setting)
    total = len(protocol.stages)
    args = dict(stage_setting=setting,last_stage=None,epochs=180,validation_interval=15,
        target_mode='boxes',batch_size=8,seed=201,memory_mode='scene' if method=='LDMR' else 'none',
        recipe='joint' if method=='Joint Training' else 'ldmr' if method=='LDMR' else 'custom',
        pseudo=method not in ('Fine-tuning','Joint Training'),
        reviewing=method=='LDMR',scene_budget=120,
        ld_epochs=review_boundaries(180,setting) if method=='LDMR' else None)
    full = {}
    for split,count in [('train',1201),('val',312)]:
        rows = [dict(sample_idx=f'{split}{i}',ldmr_protocol_id=protocol.identity,
                     instances=[dict(bbox_label_3d=i%35)]) for i in range(count)]
        path = root/(split+'.pkl')
        path.write_bytes(pickle.dumps(dict(metainfo=dict(classes=protocol.names,
            ldmr_protocol_id=protocol.identity),data_list=rows)))
        args[split+'_info'] = str(path)
        full[split] = rows
    state = dict(status='complete',protocol_id=protocol.identity,memory_mode=args['memory_mode'],
        completed_stages=list(range(1,total+1)),commands=[dict(label=f's{s}_{op}',returncode=0)
            for s in range(1,total+1) for op in stage_operations(s,args['memory_mode'],args['pseudo'])])
    shared = dict(run=str(root),protocol_id=protocol.identity,memory_mode=args['memory_mode'])
    weights = dict(shared,input_files_verified=True,source_files_match_now=True,
        changed_or_missing_sources=[],stages=[dict(stage=s,epoch=180,finite_model_and_optimizer=True,
            learned_weight_transfer_exact=s>1,loaded_initialization_verified=s>1)
            for s in range(1,total+1)])
    log = root/'training.log'; log.write_text('fixture validation log')
    metrics = dict(shared,stages=[],evidence_sha256={str(log):sha256(log)})
    for s in range(1,total+1):
        values = {f'{name}_AP_{threshold}': value for name in protocol.decoder_classes(s)
                  for threshold, value in [('0.25', .25), ('0.50', ap50)]}
        values.update({'mAP_0.25':.25,'mAP_0.50':ap50})
        count = len(stage_records(full['val'],protocol,s,evaluation=True))
        metrics['stages'].append(dict(stage=s,validations=[dict(epoch=e,validation_scenes=count,metrics=values)
                                                       for e in range(15,181,15)]))
    for name,value in [('arguments',args),('status',state),('checkpoints',weights),('metrics',metrics),
                       ('source_hashes',{}),('input_hashes',{})]:
        (root/(name+'.json')).write_text(json.dumps(value))
    return args


def make_receipt(root):
    value = describe(root,root/'checkpoints.json',root/'metrics.json')
    args = json.loads((root/'arguments.json').read_text())
    paths = [root/(n+'.json') for n in ('arguments','status','source_hashes','input_hashes','checkpoints','metrics')]
    paths += [Path(args[s+'_info']) for s in ('train','val')]
    evidence = json.loads((root/'metrics.json').read_text())['evidence_sha256']
    value['evidence_sha256'] = dict(evidence,**{str(p):sha256(p) for p in paths})
    return value


@pytest.mark.parametrize('setting', ['scannet35_s3_freqorder_15_10_10','scannet35_s5_freqorder',
                                   'scannet35_s10_freqorder_4444433333'])
@pytest.mark.parametrize('method',['Fine-tuning','Pseudo labeling','LDMR'])
def test_full_protocol_and_method_receipt_contract(tmp_path,setting,method):
    fixture_run(tmp_path,setting,method)
    result = make_receipt(tmp_path)
    actual = validate_result(result)
    assert actual['method'] == method
    assert actual['final_metrics'] == {'mAP_0.25':.25,'mAP_0.50':.25}
    assert actual['stage_count'] == len(ScanNet35Protocol(setting).stages)


@pytest.mark.parametrize('fault',['partial','short','wrong_method','failed_command','not_loaded',
                                'nonfinite_audit','missing_class','wrong_mean','wrong_scene_count'])
def test_rejects_incomplete_or_misclassified_run_evidence(tmp_path,fault):
    fixture_run(tmp_path,'scannet35_s5_freqorder','LDMR')
    if fault in ('partial','short','wrong_method'):
        path = tmp_path/'arguments.json'; value = json.loads(path.read_text())
        value[{'partial':'last_stage','short':'epochs','wrong_method':'reviewing'}[fault]] = {
            'partial':2,'short':12,'wrong_method':False}[fault]
    elif fault == 'failed_command':
        path = tmp_path/'status.json'; value = json.loads(path.read_text()); value['commands'][-1]['returncode']=1
    elif fault in ('not_loaded','nonfinite_audit'):
        path = tmp_path/'checkpoints.json'; value = json.loads(path.read_text())
        value['stages'][1]['loaded_initialization_verified' if fault=='not_loaded' else 'finite_model_and_optimizer']=False
    else:
        path = tmp_path/'metrics.json'; value = json.loads(path.read_text())
        final = value['stages'][-1]['validations'][-1]
        if fault == 'wrong_scene_count':final['validation_scenes']=2
        elif fault == 'missing_class':del final['metrics']['chair_AP_0.25']
        else:final['metrics']['mAP_0.25']=.9
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError):make_receipt(tmp_path)


def test_receipt_requires_unchanged_complete_evidence_inventory(tmp_path):
    fixture_run(tmp_path,'scannet35_s3_freqorder_15_10_10','LDMR')
    result = make_receipt(tmp_path)
    result['evidence_sha256'].pop(str(tmp_path/'checkpoints.json'))
    with pytest.raises(ValueError,match='inventory'):validate_result(result)
    result = make_receipt(tmp_path)
    (tmp_path/'training.log').write_text('changed log')
    with pytest.raises(ValueError,match='changed'):validate_result(result)


def test_table_cell_requires_matching_method_threshold_and_protocol(tmp_path):
    fixture_run(tmp_path,'scannet35_s3_freqorder_15_10_10','Pseudo labeling',ap50=.125)
    result = make_receipt(tmp_path)
    (tmp_path/'receipt.json').write_text(json.dumps(result))
    entry = dict(table='1A',backbone='UniDet3D',method='Pseudo labeling',result='New',
                 column='ScanNetV2 3-stg',value=25.,source='receipt.json',
                 kind='audited full class-incremental training')
    assert validate_table_cell(entry,tmp_path) == dict(kind=entry['kind'], source='receipt.json',
                                                       sha256=sha256(tmp_path/'receipt.json'))
    validate_table_cell(dict(entry, table='1B', value=12.5), tmp_path)
    for key,value in [('column','ScanNetV2 5-stg'),('method','LDMR'),('backbone','TR3D'),
                      ('result','Reproduced'),('value',26.),('table','1B'),('table','2A'),
                      ('source','../outside.json')]:
        changed = dict(entry,**{key:value})
        with pytest.raises(ValueError):validate_table_cell(changed,tmp_path)


def test_joint_result_supplies_one_value_across_three_stage_columns(tmp_path):
    fixture_run(tmp_path,'scannet35_joint_freqorder','Joint Training')
    result = make_receipt(tmp_path)
    assert result['task'] == 'class_joint_training' and result['stage_count'] == 1
    assert result['method'] == 'Joint Training'
    (tmp_path/'receipt.json').write_text(json.dumps(result))
    for table in ('1A','1B'):
        for stages in (3,5,10):
            entry = dict(table=table,backbone='UniDet3D',method='Joint Training',result='New',
                column=f'ScanNetV2 {stages}-stg',value=25.,source='receipt.json',
                kind='audited full class-incremental training')
            validate_table_cell(entry,tmp_path)
    entry['method'] = 'Fine-tuning'
    with pytest.raises(ValueError,match='task/method'):validate_table_cell(entry,tmp_path)


@pytest.mark.parametrize('change',[dict(pseudo=True),dict(reviewing=True),dict(memory_mode='scene'),
                                    dict(recipe='custom'),dict(ld_epochs=[0,180])])
def test_joint_result_rejects_incremental_components(tmp_path,change):
    fixture_run(tmp_path,'scannet35_joint_freqorder','Joint Training')
    path = tmp_path/'arguments.json';args=json.loads(path.read_text());args.update(change)
    path.write_text(json.dumps(args))
    with pytest.raises(ValueError):make_receipt(tmp_path)


def test_shared_base_result_retains_identity_and_requires_audit(tmp_path):
    fixture_run(tmp_path,'scannet35_s5_freqorder','Fine-tuning')
    path=tmp_path/'status.json'; state=json.loads(path.read_text())
    state['imported_base']=dict(donor_run='/historical/run',checkpoint_sha256='base-digest',
        donor_source_hashes={'/historical/source.py':'source-digest'},
        interpretation='Historical shared base')
    path.write_text(json.dumps(state))
    with pytest.raises(ValueError,match='shared-base'):make_receipt(tmp_path)
    path=tmp_path/'checkpoints.json'; weights=json.loads(path.read_text())
    weights['imported_base_verified']=True;path.write_text(json.dumps(weights))
    result=make_receipt(tmp_path)
    assert validate_result(result)['shared_base']['donor_run']=='/historical/run'
    assert result['shared_base']['checkpoint_sha256']=='base-digest'

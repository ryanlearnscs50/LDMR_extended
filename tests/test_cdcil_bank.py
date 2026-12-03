import json
from pathlib import Path
import pytest
from ldmr_cdcil.bank import replay_seats
from ldmr_cdcil.contract import PROTOCOL_ID,stage_spec
from ldmr_cdcil.contexts import replay_context
from ldmr_cdcil.learning_dynamics import scoring_protocol
from ldmr_unidet3d.sequence import sha256


def fixture_bank(root,diagnostic=False):
    root.mkdir();protocol=scoring_protocol()
    path='/native/scannet/a.bin'
    (root/'replay_seats.json').write_text(json.dumps([dict(scene_id=protocol.scene_key('scannet','a.bin'),save_stage=1)]))
    (root/'bank.pkl').write_bytes(b'fixture; the reader only verifies the published hash')
    (root/'scores.json').write_text('{}')
    (root/'collection.json').write_text('{}')
    digest=sha256(root/'collection.json')
    original=dict(status='complete',stage=1,collection_complete_sha256=digest,
        context=dict(protocol_id=protocol.identity,diagnostic=diagnostic,budget=120,
            scene_counts={str(i):stage_spec(i)['train_scenes'] for i in range(1,7)}),
        artifacts={n:sha256(root/n) for n in ('bank.pkl','replay_seats.json','scores.json')})
    (root/'complete.json').write_text(json.dumps(original))
    seats=[dict(lidar_path=path,context=replay_context('scannet',1,'revealed'))]
    payload=dict(version=1,status='complete',cdcil_protocol_id=PROTOCOL_ID,stage=1,analysis_only=diagnostic,
        collection_sha256=digest,evidence={str(root/'complete.json'):sha256(root/'complete.json'),
        str(root/'collection.json'):digest},previous=None,replay_seats=seats)
    (root/'aligned.json').write_text(json.dumps(payload))
    return sha256(root/'aligned.json'),seats


def test_read_bank_binds_selected_scene_and_native_context(tmp_path):
    root=tmp_path/'bank';digest,seats=fixture_bank(root)
    assert replay_seats(root,1,digest)==seats
    with pytest.raises(ValueError):replay_seats(root,2,digest)


def test_diagnostic_bank_never_enters_full_sequence(tmp_path):
    root=tmp_path/'bank';digest,seats=fixture_bank(root,True)
    with pytest.raises(ValueError):replay_seats(root,1,digest)
    assert replay_seats(root,1,digest,allow_diagnostic=True)==seats


@pytest.mark.parametrize('name',['bank.pkl','scores.json','replay_seats.json','collection.json','complete.json','aligned.json'])
def test_bank_or_upstream_evidence_drift_is_rejected(tmp_path,name):
    root=tmp_path/'bank';digest,_=fixture_bank(root)
    with (root/name).open('ab') as stream:stream.write(b' ')
    with pytest.raises(ValueError):replay_seats(root,1,digest)


def test_historical_collection_cannot_supply_aligned_bank(tmp_path):
    from ldmr_cdcil.ld_collection import load
    (tmp_path/'context.json').write_text('{}')
    (tmp_path/'complete.json').write_text(json.dumps(dict(status='complete')))
    with pytest.raises(ValueError,match='historical'):
        load(tmp_path,1,sha256(tmp_path/'complete.json'))


@pytest.mark.parametrize('change',['budget','counts','over_budget'])
def test_resealed_wrong_bank_allocation_is_rejected(tmp_path,change):
    root=tmp_path/'bank';fixture_bank(root)
    original=json.loads((root/'complete.json').read_text())
    if change=='budget':original['context']['budget']=119
    elif change=='counts':original['context']['scene_counts']['1']+=1
    else:original['context']['budget']=121
    (root/'complete.json').write_text(json.dumps(original))
    aligned=json.loads((root/'aligned.json').read_text())
    aligned['evidence'][str(root/'complete.json')]=sha256(root/'complete.json')
    (root/'aligned.json').write_text(json.dumps(aligned))
    with pytest.raises(ValueError,match='allocation'):
        replay_seats(root,1,sha256(root/'aligned.json'))

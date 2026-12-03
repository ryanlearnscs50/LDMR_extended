"""Dataset measurement pools must retain saved domains and exact geometry."""
from copy import deepcopy
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'adapters'))
from ldmr_unidet3d.dataset_collection import dataset_seat_pool, bind_dataset_geometry
from ldmr_unidet3d.dataset_protocol import DatasetIncrementalProtocol, DATASET_ORDER


def test_measurement_digest_survives_integer_label_map_json_roundtrip():
    import json
    from ldmr_unidet3d.collection import context_digest
    from ldmr_unidet3d.dataset_collection import persisted_measurement_context
    original = {'training_config': {'label_mapping': {i: i - 1 for i in range(18)}}}
    reloaded = json.loads(json.dumps(original))
    assert context_digest(original) != context_digest(reloaded)
    persisted = persisted_measurement_context(original)
    assert context_digest(persisted) == context_digest(json.loads(json.dumps(persisted)))
    assert persisted == reloaded
    assert 10 in original['training_config']['label_mapping']


def fixture():
    protocol=DatasetIncrementalProtocol({d:['chair',d] for d in DATASET_ORDER})
    records=[]
    for domain in DATASET_ORDER[:2]:
        for basename in ('same.bin','second.bin'):
            path='/fixture/'+domain+'/points/'+basename
            labels=np.array(protocol.local_to_global[domain],dtype=np.int64)
            records.append(dict(sample_idx=protocol.scene_key(domain,basename),
                dataset=domain,lidar_points=dict(lidar_path=path),annos=dict(gt_num=2,
                gt_boxes_upright_depth=np.ones((2,6)),**{'class':labels})))
    return protocol,records


def test_current_diagnostic_limit_preserves_all_qualified_old_seats():
    p,rows=fixture()
    replay=[dict(scene_id=r['sample_idx'],save_stage=1) for r in rows[:2]]
    seats=dataset_seat_pool(rows,p,2,replay,scene_limit=1)
    assert len(seats)==3
    assert [r['save_stage'] for r in seats]==[1,1,2]
    geometry={r['scene_id']:dict(lidar_points=dict(lidar_path=r['lidar_path']),
        lidar_path=r['lidar_path'],super_pts_path=r['lidar_path'].replace('/points/','/super/')) for r in seats}
    assert len(bind_dataset_geometry(seats,geometry))==3
    for seat in seats:
        assert set(seat['labels'])==set(p.local_to_global[seat['dataset']])
    geometry[seats[0]['scene_id']]['ann_info']={'hidden':True}
    with pytest.raises(ValueError,match='annotation-free'):bind_dataset_geometry(seats,geometry)


def test_missing_duplicate_wrong_domain_and_future_replay_rejected():
    p,rows=fixture()
    with pytest.raises(ValueError,match='saved replay'):dataset_seat_pool(rows,p,2,[])
    seat=dict(scene_id=rows[0]['sample_idx'],save_stage=1)
    with pytest.raises(ValueError,match='duplicate'):dataset_seat_pool(rows,p,2,[seat,seat])
    with pytest.raises(ValueError,match='missing'):dataset_seat_pool(rows[1:],p,2,[seat])
    bad=dict(seat,save_stage=2)
    with pytest.raises(ValueError,match='previous-domain'):dataset_seat_pool(rows,p,2,[bad])
    bad=dict(scene_id=rows[2]['sample_idx'],save_stage=1)
    # A current-domain row cannot be smuggled into the old replay pool.
    with pytest.raises(ValueError,match='missing'):dataset_seat_pool(rows,p,2,[bad])


def test_native_gt_visibility_and_point_identity_cannot_drift():
    p,rows=fixture()
    replay=[dict(scene_id=rows[0]['sample_idx'],save_stage=1)]
    bad=deepcopy(rows);bad[0]['annos']['class'][0]=len(p.global_classes)
    with pytest.raises(ValueError,match='native visibility'):dataset_seat_pool(bad,p,2,replay)
    bad=deepcopy(rows);bad[0]['lidar_points']['lidar_path']='/wrong/scannet/other.bin'
    with pytest.raises(ValueError,match='qualified'):dataset_seat_pool(bad,p,2,replay)
    assert len(dataset_seat_pool(rows,p,1,[]))==2

"""Prepare immutable native training pools for aligned online LD observation."""
from copy import deepcopy
import json
from pathlib import Path
import pickle
import numpy as np
from .contract import ORDER, PROTOCOL_ID, REFERENCE, stage_spec
from .contexts import prediction_context, replay_context
from .learning_dynamics import scoring_protocol
from .configuration import training_config
from .preflight import sha256


def validate_context(context, stage, *, allow_diagnostic=False, detector="unidet3d"):
    from ldmr_unidet3d.reviewing import review_boundaries
    if detector not in ("unidet3d", "tr3d") or context.get("detector", "unidet3d") != detector:
        raise ValueError("LD context detector mismatch")
    protocol = scoring_protocol()
    spec = stage_spec(stage)
    diagnostic = context.get('diagnostic_scene_limit')
    if (context.get('version') != 2 or context.get('cdcil_protocol_id') != PROTOCOL_ID
            or context.get('protocol_id') != protocol.identity or context.get('stage') != stage
            or context.get('expected_steps') != review_boundaries(spec['epochs'])
            or context.get('prediction_context') != prediction_context(stage, list(ORDER[:stage]))
            or context.get('q_metric') != 'f1' or context.get('iou_thr') != .25
            or context.get('eps') != 1e-9):
        raise ValueError('LD context differs from aligned protocol/measurement schedule')
    if diagnostic is not None and (not allow_diagnostic or type(diagnostic) is not int or diagnostic < 1):
        raise ValueError('diagnostic LD context cannot enter full training')
    seats, geometry = context['seats'], context['geometry']
    if not seats or len(seats) != len(geometry):
        raise ValueError('LD requires matching nonempty native seats and geometry')
    keys, paths = set(), set()
    for seat, row in zip(seats, geometry):
        saved, domain, path = seat['save_stage'], seat['dataset'], seat['lidar_path']
        if (type(saved) is not int or not 1 <= saved <= stage or domain != ORDER[saved-1]
                or domain not in Path(path).parts
                or seat['scene_id'] != protocol.scene_key(domain, Path(path).name)
                or seat.get('target_context') != replay_context(domain, saved, 'native')):
            raise ValueError('LD saved target identity differs from native arrival context')
        key = (seat['scene_id'], saved)
        if key in keys or path in paths:
            raise ValueError('duplicate LD seat or point identity')
        keys.add(key); paths.add(path)
        if (set(row) - {'lidar_points','lidar_path','super_pts_path','axis_align_matrix'}
                or row.get('lidar_path') != path or row.get('lidar_points', {}).get('lidar_path') != path
                or (detector == 'unidet3d' and not row.get('super_pts_path'))
                or (detector == 'tr3d' and 'super_pts_path' in row)):
            raise ValueError('LD geometry contains annotations or differs from saved scene')
        boxes, labels = np.asarray(seat['boxes']), np.asarray(seat['labels'])
        # Empty saved GT is legitimate; retain its serialized box width.
        if boxes.size == 0: boxes = boxes.reshape(0, seat['box_dim'])
        if (boxes.ndim != 2 or boxes.shape[1] not in (6,7) or labels.shape != (len(boxes),)
                or not np.isfinite(boxes).all() or np.any(boxes[:,3:6] < 0)
                or (len(labels) and labels.dtype.kind not in 'iu')
                or not np.isin(labels, protocol.local_to_global[domain]).all()):
            raise ValueError('LD GT differs from native saved-domain visibility')
    current = sum(s['save_stage'] == stage for s in seats)
    expected = min(diagnostic, spec['train_scenes']) if diagnostic is not None else spec['train_scenes']
    if current != expected or (stage > 1 and current == len(seats)):
        raise ValueError('LD pool must include all current candidates and saved replay')
    return context


def prepare(stage, roots, exports_path, replay_seats, output, *, seed=0, scene_limit=None):
    """Bind official native exports to actual loader geometry and train-only seats."""
    from mmdet3d.registry import DATASETS
    from mmengine.registry import init_default_scope
    from incremental.config_builders import dataset_registry, load_joint_cfg
    from ldmr_unidet3d.dataset_collection import dataset_seat_pool, persisted_measurement_context
    from ldmr_unidet3d.dataset_geometry import geometry_record
    from ldmr_unidet3d.sequence import verify_hashes
    from ldmr_unidet3d.reviewing import review_boundaries
    import unidet3d, incremental
    init_default_scope('mmdet3d')
    protocol = scoring_protocol(); spec = stage_spec(stage)
    output = Path(output).resolve()
    if output.exists(): raise ValueError('LD context output already exists')
    exports_path = Path(exports_path).resolve()
    exports = json.loads(exports_path.read_text())
    inputs = {str(exports_path): sha256(exports_path)}
    records, geometry_by_path, annotations = [], {}, set()
    for saved, domain in enumerate(ORDER[:stage], 1):
        path = Path(exports[domain]['train']).resolve()
        inputs[str(path)] = sha256(path)
        payload = pickle.loads(path.read_bytes())
        if (payload['protocol_id'] != protocol.identity or payload['dataset'] != domain
                or payload['split'] != 'train' or tuple(payload['global_classes']) != protocol.global_classes
                or {d:tuple(v) for d,v in payload['dataset_classes'].items()} != protocol.classes
                or len(payload['records']) != stage_spec(saved)['train_scenes']):
            raise ValueError('LD needs full matching native training exports')
        inputs.update(payload['annotations_sha256']); records.extend(payload['records'])
        cfg = training_config(saved, roots, output/'unused', output/'unused.pth',
                              previous=output/'unused.pth' if saved > 1 else None, workers=0)
        validation = set()
        val = DATASETS.build(cfg.val_dataloader.dataset)
        for child in val.datasets:
            inputs[str(Path(child.ann_file).resolve())] = sha256(child.ann_file)
            n = len(child.data_address) if child.serialize_data else len(child.data_list)
            validation.update(str(Path(child.get_data_info(i)['lidar_points']['lidar_path']).resolve()) for i in range(n))
        ds = DATASETS.build(cfg.train_dataloader.dataset)
        for child in ds.datasets:
            annotation = str(Path(child.ann_file).resolve())
            if payload['annotations_sha256'].get(annotation) != sha256(annotation):
                raise ValueError('native loader annotations differ from exported training GT')
            annotations.add(annotation)
            n = len(child.data_address) if child.serialize_data else len(child.data_list)
            for i in range(n):
                info = child.get_data_info(i)
                point = str(Path(info['lidar_points']['lidar_path']).resolve())
                if point in validation or point in geometry_by_path:
                    raise ValueError('LD training pool overlaps validation or duplicates scenes')
                info['lidar_path'] = point
                geometry_by_path[point] = geometry_record(info)
    verify_hashes(inputs, 'aligned native LD inputs')
    # Replay inputs use the same scene/context representation as the replay dataset.
    requested = []
    for seat in replay_seats:
        ctx = seat['context']; domain = ctx['dataset']; saved = ctx['saved_stage']
        if ctx != replay_context(domain, saved, 'revealed') or not 1 <= saved < stage or domain != ORDER[saved-1]:
            raise ValueError('LD replay must come from an earlier native arrival stage')
        requested.append(dict(scene_id=protocol.scene_key(domain, Path(seat['lidar_path']).name), save_stage=saved))
    seats = dataset_seat_pool(records, protocol, stage, requested, scene_limit)
    # Validate full point identity too, not just basename-qualified scene ID.
    expected_replay = {str(Path(s['lidar_path']).resolve()) for s in replay_seats}
    if {str(Path(s['lidar_path']).resolve()) for s in seats if s['save_stage'] < stage} != expected_replay:
        raise ValueError('requested replay paths differ from exported saved scenes')
    records_by_id = {r['sample_idx']:r for r in records}
    geometry = []
    for seat in seats:
        point = str(Path(seat['lidar_path']).resolve()); seat['lidar_path'] = point
        row = deepcopy(geometry_by_path[point])
        geometry.append(row)
        seat['target_context'] = replay_context(seat['dataset'], seat['save_stage'], 'native')
        seat['box_dim'] = int(np.asarray(records_by_id[seat['scene_id']]['annos']['gt_boxes_upright_depth']).shape[1])
        for p in (point, row['super_pts_path']): inputs[str(Path(p).resolve())] = sha256(p)
    registry = dataset_registry(load_joint_cfg())
    repo = REFERENCE.parent.parent.parent
    sources = list(REFERENCE.parent.parent.rglob('*.py')) + list(Path(unidet3d.__file__).parent.rglob('*.py'))
    sources += [repo/p for p in ('mmdet3d/core/evaluation/scene_class_stats.py',
        'mmdet3d/datasets/scene_memory_bank.py',
        'mmdet3d/utils/learning_dynamics_scoring.py','mmdet3d/utils/reviewing_sampling.py',
        'tools/incremental_scene/reviewing_ld.py',
        'configs/incremental/scannet/tr3d_dynamic_head_s5_scene_memory_ld_design2_reviewing.py')]
    context = persisted_measurement_context(json.loads(json.dumps(dict(version=2,
        protocol_id=protocol.identity, cdcil_protocol_id=PROTOCOL_ID, stage=stage,
        dataset_classes=protocol.classes, prediction_context=prediction_context(stage,list(ORDER[:stage])),
        expected_steps=review_boundaries(spec['epochs']), seed=seed, inputs=inputs,
        sources={str(p.resolve()):sha256(p) for p in sources}, seats=seats, geometry=geometry,
        inference_pipelines={d:registry[d]['val_entry']['pipeline'] for d in ORDER[:stage]},
        iou_thr=.25,q_metric='f1',eps=1e-9,diagnostic_scene_limit=scene_limit),
        default=lambda x:x.tolist(), allow_nan=False)))
    validate_context(context,stage,allow_diagnostic=scene_limit is not None)
    verify_hashes(inputs,'aligned LD inputs')
    output.mkdir(parents=True,exist_ok=False)
    path = output/'context.json'; path.write_text(json.dumps(context,indent=2,allow_nan=False)+'\n')
    return dict(path=str(path),sha256=sha256(path),seats=len(seats),analysis_only=scene_limit is not None)

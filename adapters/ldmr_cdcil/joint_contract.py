"""Separate native joint upper-bound recipe, never an incremental stage."""
import hashlib,json
from .contract import ORDER,PARTITIONS,SAMPLES_PER_EPOCH,stage_spec,PROTOCOL_ID


def contract(detector):
    if detector not in ('tr3d','unidet3d'):raise ValueError('unknown joint detector')
    return dict(method='joint',detector=detector,recipe='upstream_native_joint_1024_epochs',
        datasets=ORDER,classes=stage_spec(6)['classes'],partitions=PARTITIONS,
        samples_per_epoch=sum(SAMPLES_PER_EPOCH),steps_per_epoch=225,epochs=1024,
        total_batch=8,world_size=2,supervision='all_native_gt_canonical_columns_per_dataset',
        vocabulary='full_union_from_start; unified_all_classes_at_evaluation',
        memory='none',optimizer='AdamW',lr=.0002,weight_decay=.05,clip=10,
        scheduler='epoch_PolyLR_power_.9',empty_gt='retained',
        initialization='fresh_TR3D' if detector=='tr3d' else 'reference_OneFormer3D_backbone',
        readout_protocol=PROTOCOL_ID)


def identity(detector):return hashlib.sha256(json.dumps(contract(detector),sort_keys=True).encode()).hexdigest()


def validate_completed(meta,detector):
    c=contract(detector)
    if (meta.get('analysis_only') or meta.get('initialization_only') or meta.get('cdcil_method')!='joint'
            or meta.get('cdcil_detector')!=detector or meta.get('joint_protocol_id')!=identity(detector)
            or meta.get('epoch')!=c['epochs'] or meta.get('iter')!=c['epochs']*c['steps_per_epoch']):
        raise ValueError('checkpoint is not a completed native joint experiment')

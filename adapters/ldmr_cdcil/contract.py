"""Detector-independent contract from the pinned Order-1 reference.

Historical fixed-union experiments have a different identity. This module
does not reinterpret their checkpoints or metrics as reference reproductions.
"""
import hashlib
import json
from pathlib import Path

REFERENCE_REVISION = '5fc0da93892691593707bebf3b8d6322b6fe3fb4'
REFERENCE_REPOSITORY = 'qianpeisheng/cdcil-finetune-minimal'
REFERENCE = Path(__file__).parent / 'reference'
ORDER = ('scannet', 'arkitscenes', 's3dis', 'multiscan', '3rscan', 'scannetpp')
EPOCHS = (512, 256, 160, 160, 96, 160)
TRAIN_SCENES = (1201, 4493, 204, 174, 385, 230)
VAL_SCENES = (312, 549, 68, 42, 47, 50)
SAMPLES_PER_EPOCH = (1201, 359, 65, 43, 57, 75)
STEPS_PER_EPOCH = (151, 45, 9, 6, 8, 10)
PARTITIONS = (1.0, .08, .33, .25, .15, .33)
REVEALED_COUNTS = (18, 26, 28, 33, 33, 99)
CONTRACT = dict(reference_repository=REFERENCE_REPOSITORY,
    reference_revision=REFERENCE_REVISION, order=ORDER, epochs=EPOCHS,
    train_scenes=TRAIN_SCENES, val_scenes=VAL_SCENES,
    samples_per_epoch=SAMPLES_PER_EPOCH, steps_per_epoch=STEPS_PER_EPOCH,
    total_batch=8, world_size=2, head_policy='sorted_revealed_plus_no_obj',
    supervision='all_current_annotations', optimizer='AdamW', lr=.0002,
    weight_decay=.05, clip_grad_max_norm=10, scheduler='PolyLR_power_0.9',
    row_initialization_seed=0, final_stage=6, evaluation_passes=2,
    evaluation='unified_uniform_pooled', evaluation_scenes=1068,
    evaluated_classes_with_gt=96, extra_memory='none')
PROTOCOL_ID = hashlib.sha256(json.dumps(CONTRACT, sort_keys=True).encode()).hexdigest()


def manifest():
    return json.loads((REFERENCE / 'incremental/class_manifest.json').read_text())


def stage_spec(stage):
    if type(stage) is not int or not 1 <= stage <= 6:
        raise ValueError('stage must be an integer in 1..6')
    i = stage - 1
    classes = manifest()['stages'][i]['revealed_classes']
    return dict(stage=stage, dataset=ORDER[i], classes=classes,
        head_rows=len(classes)+1, epochs=EPOCHS[i], partition=PARTITIONS[i],
        train_scenes=TRAIN_SCENES[i], validation_scenes=VAL_SCENES[i],
        samples_per_epoch=SAMPLES_PER_EPOCH[i], steps_per_epoch=STEPS_PER_EPOCH[i],
        optimizer_steps=EPOCHS[i]*STEPS_PER_EPOCH[i], protocol_id=PROTOCOL_ID)


def validate_checkpoint_metadata(meta, stage):
    spec = stage_spec(stage)
    if (meta.get('cdcil_protocol_id') != PROTOCOL_ID
            or meta.get('cdcil_stage') != stage
            or meta.get('cdcil_method') != 'fine_tuning'
            or meta.get('epoch') != spec['epochs']
            or meta.get('iter') != spec['optimizer_steps']):
        raise ValueError('checkpoint is not a completed reference-aligned stage; '
                         'historical fixed-head/180-pass checkpoints cannot be reused')


def validate_final_result(result, require_domains=False):
    if (result.get('protocol_id') != PROTOCOL_ID or result.get('stage') != 6
            or result.get('passes') != 2 or result.get('analysis_only')
            or result.get('evaluation') != 'unified_uniform_pooled'):
        raise ValueError('not a two-pass final reference-aligned result')
    import math
    passes = result.get('per_pass', [])
    if len(passes) != 2:
        raise ValueError('exactly two actual evaluation passes required')
    for p in passes:
        if (p.get('pooled/n_scenes') != 1068
                or p.get('pooled/n_classes_total') != 99
                or p.get('pooled/n_classes_scored') != 96):
            raise ValueError('pooled population or vocabulary differs from reference')
        for key in ('pooled/mAP_0.25', 'pooled/mAP_0.50'):
            value = p.get(key)
            if not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError('missing or invalid pooled AP')
    expected = {key: sum(p[key] for p in passes)/2
                for key in ('pooled/mAP_0.25', 'pooled/mAP_0.50')}
    def valid_ap(value):
        return type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 1
    if any(not valid_ap(result.get('mean', {}).get(k))
           or abs(result['mean'][k]-v) > 1e-12 for k,v in expected.items()):
        raise ValueError('reported mean must be the arithmetic mean of the two pooled passes')
    if require_domains or 'per_dataset_mean' in result or 'dataset_arithmetic_average' in result:
        domains = result.get('per_dataset_mean', {})
        average = result.get('dataset_arithmetic_average', {})
        if set(domains) != set(ORDER):
            raise ValueError('all six dataset metrics are required')
        for threshold in ('0.25', '0.50'):
            key = 'mAP_' + threshold
            if any(not valid_ap(domains[d].get(key)) for d in ORDER):
                raise ValueError('missing or invalid per-dataset AP')
            expected_average = sum(domains[d][key] for d in ORDER)/len(ORDER)
            if (not valid_ap(average.get(key))
                    or abs(average[key]-expected_average) > 1e-12):
                raise ValueError('dataset average must be the arithmetic mean of all six domains')
            # Neutral scoring retains domain values in each pass; the reference
            # extract_pooled adapter retains only pooled fields.
            if any(d+'/'+key in p for d in ORDER for p in passes):
                for d in ORDER:
                    values = [p.get(d+'/'+key) for p in passes]
                    if (not all(valid_ap(v) for v in values)
                            or abs(domains[d][key]-sum(values)/2) > 1e-12):
                        raise ValueError('dataset mean differs from its two actual passes')
    return expected

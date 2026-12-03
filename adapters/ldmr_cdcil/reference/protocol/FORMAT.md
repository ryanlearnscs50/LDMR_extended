# Neutral prediction format (`cdcil-pred-v1`)

One file per evaluation pass, written with `protocol/neutral_format.py`
(standard library + numpy only, so it runs in any detector framework).
A pickle of:

```python
{
  'header': {
    'format': 'cdcil-pred-v1',
    'kind': 'pred',                 # or 'gt'
    'classes': [...],               # the stage vocabulary; labels index into it
    'box_type_3d': 'Depth',
  },
  'records': [ {                    # one per validation scene
    'dataset': 'scannet',           # scannet | arkitscenes | s3dis | multiscan | 3rscan | scannetpp
    'scene':   'scene0011_00',      # point-cloud file name without extension
    'boxes':   float32 (N, 7),      # x, y, z_bottom, dx, dy, dz, yaw
    'scores':  float32 (N,),
    'labels':  int64 (N,),          # index into header['classes']
    'with_yaw': bool,               # True only for ARKitScenes
  }, ... ]
}
```

**Boxes** are the `.tensor` of an mmdet3d `DepthInstance3DBoxes`: depth
coordinates, **bottom-centre** origin (z is the box bottom, not its centre),
sizes, yaw in radians. Both mmdet3d 1.0 (TR3D) and 1.4 (this repository) use
this internal layout, so `pred_boxes.tensor.cpu().numpy()` is correct in
either. A gravity-centre box `(cx, cy, cz, dx, dy, dz)` converts as
`z_bottom = cz - dz / 2`. Axis-aligned datasets may pass 6 columns; yaw is
padded with 0 and `with_yaw` must be False.

**Labels** for the stage-6 score index the 99-class vocabulary in
`header['classes']` of `protocol/gt_val_stage6.pkl` (= column `class` of
`protocol/stage_classes.csv` at stage 6, sorted alphabetically, no `no_obj`).
The model is not told which dataset a scene comes from: one vocabulary for
every scene.

**Scenes**: every record of `protocol/gt_val_stage6.pkl` must have a
prediction record with the same `(dataset, scene)`; `score.py` refuses
missing scenes unless `--allow-missing` (they then score as empty). Record
order does not matter; the scorer uses the ground-truth file's order.

**Ground-truth file** (`kind='gt'`): same record layout, `scores` all 1.0,
`labels` in each dataset's **own canonical** class list
(`header['datasets_canonical_classes'][dataset]`); the scorer maps them to
the stage vocabulary by class name, exactly as the in-runner metric does.

Score:

```bash
python -m protocol.score --gt protocol/gt_val_stage6.pkl --pred pass0.pkl pass1.pkl --out score.json
```

The reported number is `pooled/mAP_0.25` averaged over the passes. Our test
pipelines sample points at random (all datasets except ScanNet), so passes of
the same checkpoint differ: six passes of our seed-0 fine-tuning checkpoint
ranged 0.0885–0.0994 (sd 0.0037). The reference numbers average two passes.
A port whose test-time processing is deterministic should still state how
many passes it averaged.

Self-check (29 October 2026): exporting our seed-0 stage-6 checkpoint and
scoring the files with `score.py` reproduced the in-runner metric of the same
pass exactly (difference 0 on all 24 pooled values and all per-dataset mAPs).


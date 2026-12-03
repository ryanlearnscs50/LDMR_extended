#!/usr/bin/env python3
"""Seal the full native training pool for TR3D online LD; no CNN execution."""
import argparse
import json
from pathlib import Path
import pickle
import sys

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO),str(REPO/'adapters')]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('config','exports-json','output','replay-seats'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--seed',type=int,default=200)
    p.add_argument('--preflight-only',action='store_true',required=True)
    args = p.parse_args()
    if args.output.exists():p.error('context output exists')
    from mmcv import Config
    from ldmr_unidet3d.dataset_protocol import DatasetIncrementalProtocol
    from ldmr_unidet3d.dataset_collection import dataset_seat_pool
    from ldmr_unidet3d.reviewing import review_boundaries
    from ldmr_unidet3d.sequence import sha256,verify_hashes
    cfg = Config.fromfile(str(args.config))
    exports = json.loads(args.exports_json.read_text())
    payload = pickle.loads(Path(exports['scannet']['train']).read_bytes())
    protocol = DatasetIncrementalProtocol(payload['dataset_classes'])
    stage = cfg.dataset_incremental.stage
    if cfg.dataset_incremental.protocol_id != protocol.identity:
        raise ValueError('TR3D LD config protocol differs from official exports')
    # Reject annotation-bearing inference transforms before online model use.
    allowed = {'LoadPointsFromFile','GlobalAlignment','MultiScaleFlipAug3D',
        'PointSample','NormalizePointsColor','DefaultFormatBundle3D','Collect3D'}
    def check(pipeline):
        for t in pipeline:
            if (t['type'] not in allowed
                    or (t['type']=='Collect3D' and t['keys'] != ['points'])
                    or (t['type']=='DefaultFormatBundle3D' and t.get('with_label',True))):
                raise ValueError('TR3D LD inference must contain points/alignment only')
            check(t.get('transforms',[]))
    check(cfg.data.test.pipeline)
    inputs = {str(p.resolve()):sha256(p) for p in (args.config,args.exports_json,args.replay_seats)}
    records,training_exports = [],[]
    for domain in protocol.seen_datasets(stage):
        path = Path(exports[domain]['train']).resolve()
        native = pickle.loads(path.read_bytes())
        if (native['protocol_id'] != protocol.identity or native['dataset'] != domain
                or native['split'] != 'train' or tuple(native['global_classes']) != protocol.global_classes):
            raise ValueError('TR3D LD requires matching official native training exports')
        inputs[str(path)] = sha256(path)
        inputs.update(native['annotations_sha256'])
        records.extend(native['records'])
        training_exports.append(str(path))
    replay = json.loads(args.replay_seats.read_text())
    seats = dataset_seat_pool(records,protocol,stage,replay)
    for seat in seats:inputs[seat['lidar_path']] = sha256(seat['lidar_path'])
    paths = list((REPO/'adapters').rglob('*.py'))+list((REPO/'mmdet3d').rglob('*.py'))
    paths += list((REPO/'tools/incremental_scene').rglob('*.py'))+list((REPO/'configs').rglob('*.py'))
    sources = {str(path.resolve()):sha256(path) for path in paths}
    verify_hashes(inputs,'TR3D LD full inputs')
    context = dict(version=1,protocol_id=protocol.identity,dataset_classes=protocol.classes,
        stage=stage,expected_steps=review_boundaries(cfg.runner.max_epochs),seed=args.seed,
        inputs=inputs,sources=sources,seats=seats,training_exports=training_exports,
        inference_pipeline=cfg.data.test.pipeline,iou_thr=.25,q_metric='f1',eps=1e-9,
        diagnostic_scene_limit=None,backbone='TR3D')
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/'context.json').write_text(json.dumps(context,indent=2,allow_nan=False)+'\n')
    report = dict(status='passed',stage=stage,seats=len(seats),
        scope='Full native training seat identities/geometry/input files and annotation-free pipeline; no CNN training',
        context_sha256=sha256(args.output/'context.json'))
    (args.output/'preflight.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__ == '__main__':main()

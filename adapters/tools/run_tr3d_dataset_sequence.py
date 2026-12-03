#!/usr/bin/env python3
"""Run six original TR3D dataset increments with optional pseudo teachers.

Launch detached with the legacy interpreter. This supervisor starts fresh
optimizers through the original stage trainer and stops on any failed boundary.
It never admits diagnostics or intermediate AP to benchmark tables.
"""
import argparse
import json
from pathlib import Path
import pickle
import sys

REPO=Path(__file__).resolve().parents[2]
TOOLS=Path(__file__).resolve().parent
sys.path.insert(0,str(REPO/'adapters'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exports-json',type=Path,required=True)
    parser.add_argument('--work-dir',type=Path,required=True)
    parser.add_argument('--python',type=Path,default=Path(sys.executable))
    parser.add_argument('--method',choices=['fine_tuning','pseudo','tr3d_obj'],default='fine_tuning')
    parser.add_argument('--epochs',type=int,default=12)
    parser.add_argument('--repeats',type=int,default=15)
    parser.add_argument('--batch-size',type=int,default=16)
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--seed',type=int,default=200)
    parser.add_argument('--diagnostic-scene-limit',type=int)
    parser.add_argument('--continue-from', type=Path, help='import only verified completed stages 1/2 of a stopped failed pseudo run')
    parser.add_argument('--zero-gradient-bbox-exp', action='store_true')
    parser.add_argument('--plan-only',action='store_true',help='verify exports and print exact commands without launching them')
    args=parser.parse_args()
    if (min(args.epochs,args.repeats,args.batch_size)<1 or args.workers<0
            or (args.diagnostic_scene_limit is not None and args.diagnostic_scene_limit<1)):
        parser.error('invalid training schedule or diagnostic scene limit')
    if args.method == 'tr3d_obj' and args.diagnostic_scene_limit is not None:
        parser.error('tr3d_obj bank publication uses the full native training population')
    if args.continue_from and (args.method != 'pseudo' or args.diagnostic_scene_limit is not None):
        parser.error('continuation is restricted to full pseudo stages 3–6')
    if args.work_dir.exists():parser.error('work directory exists; refusing to overwrite')
    for name in ('exports_json','work_dir','python'):
        setattr(args,name,getattr(args,name).absolute())
    if not args.python.is_file():parser.error('legacy interpreter does not exist')
    from ldmr_unidet3d.dataset_protocol import DATASET_ORDER,DatasetIncrementalProtocol
    from ldmr_unidet3d.sequence import sha256,verify_hashes
    from ldmr_tr3d.dataset_sequence import run_sequence,sequence_plan
    inputs={str(args.exports_json):sha256(args.exports_json)}
    exports=json.loads(args.exports_json.read_text())
    if set(exports)!=set(DATASET_ORDER):parser.error('exports JSON must cover exactly six native datasets')
    protocol=None;sizes=dict(train={},val={});point_paths=dict(train=set(),val=set())
    train_paths={};validation_annotations={}
    for domain in DATASET_ORDER:
        for split in ('train','val'):
            path=Path(exports[domain][split]).resolve();inputs[str(path)]=sha256(path)
            payload=pickle.loads(path.read_bytes());native=DatasetIncrementalProtocol(payload['dataset_classes'])
            if (payload.get('format_version')!=1 or payload.get('protocol_id')!=native.identity
                    or payload.get('dataset')!=domain or payload.get('split')!=split
                    or tuple(payload['global_classes'])!=native.global_classes
                    or (protocol is not None and protocol.identity!=native.identity)):
                raise ValueError('TR3D native export identity/split mismatch')
            protocol=native;rows=payload['records'];ids=[r['sample_idx'] for r in rows]
            if not rows or len(ids)!=len(set(ids)) or any(r['dataset']!=domain for r in rows):
                raise ValueError('TR3D native export has empty, duplicate or misrouted scenes')
            if any(r['sample_idx']!=native.scene_key(domain,Path(r['lidar_points']['lidar_path']).name) for r in rows):
                raise ValueError('TR3D native scene identity differs from its point path')
            point_paths[split].update(r['lidar_points']['lidar_path'] for r in rows)
            limit=args.diagnostic_scene_limit
            sizes[split][domain]=len(rows) if limit is None else min(limit,len(rows))
            if split=='train':train_paths[domain]=[r['lidar_points']['lidar_path'] for r in rows[:limit]]
            else:validation_annotations[exports[domain][split]]=inputs[str(path)]
            inputs.update(payload['annotations_sha256'])
    if point_paths['train'] & point_paths['val']:
        raise ValueError('TR3D native training and validation point paths overlap')
    verify_hashes(inputs,'TR3D native export metadata')
    sources=list((REPO/'adapters').rglob('*.py'))+list((REPO/'mmdet3d').rglob('*.py'))
    sources+=list((REPO/'configs').rglob('*.py'))
    hashes={str(p):sha256(p) for p in sources}
    settings={key:str(value) if isinstance(value,Path) else value for key,value in vars(args).items() if key!='plan_only'}
    settings['scene_counts']=sizes
    settings['train_scene_paths']=train_paths
    settings['validation_annotations']=validation_annotations
    if args.plan_only:
        print(json.dumps(dict(protocol_id=protocol.identity,settings=settings,
            commands=sequence_plan(settings,TOOLS)),indent=2))
        return
    run_sequence(settings,TOOLS,protocol,hashes,inputs)


if __name__=='__main__':
    from ldmr_unidet3d.processes import termination_handler
    with termination_handler():main()

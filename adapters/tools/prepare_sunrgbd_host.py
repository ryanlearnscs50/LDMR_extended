#!/usr/bin/env python3
"""Prepare SUN40 host metadata and geometry-only groups in a new directory.

Original point rows, labels, yaw, zero-height GT and every validation scene are
preserved. Geometry voxel groups are a new host transfer choice, not mesh-based
UniDet3D superpoints or an original SUN recipe claim.
"""
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import pickle
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from ldmr_unidet3d.sunrgbd import (
    SUN_CONFIGS, SunRGBD40Protocol, convert_info, restore_v2_instances, verify_files, voxel_groups,
)
from ldmr_unidet3d.sequence import sha256


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train-info',type=Path,required=True)
    parser.add_argument('--val-info',type=Path,required=True)
    parser.add_argument('--data-root',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--voxel-size',type=float,default=.05)
    parser.add_argument('--official-3d', type=Path, metavar='SUNRGBDMeta3DBB_v2.mat',
                        help='restore missing cuboids from the official v2 file in both splits')
    args=parser.parse_args()
    output=args.output_dir.absolute()
    root=args.data_root.resolve()
    if root==output or root in output.parents or output in root.parents:
        parser.error('output must be separate from original SUN data')
    output.mkdir(parents=True,exist_ok=False)
    state=dict(status='running',pid=os.getpid(),scope='full SUN input preparation only; no detector execution',
               grouping=dict(type='geometry_voxels',voxel_size=args.voxel_size),splits={})
    def save():
        temp=output/'status.tmp';temp.write_text(json.dumps(state,indent=2)+'\n');temp.replace(output/'status.json')
    save()
    try:
        import numpy as np
        protocol=SunRGBD40Protocol();inputs={};full={};ids={}
        official = None
        if args.official_3d is not None:
            from scipy.io import loadmat
            path = args.official_3d.resolve()
            inputs[str(path)] = sha256(path)
            official = loadmat(path, variable_names=['SUNRGBDMeta'], squeeze_me=True,
                               struct_as_record=False)['SUNRGBDMeta']
            if official.shape != (10335,):
                raise ValueError('Expected the full 10,335-scene SUN RGB-D v2 cuboid index')
            state['official_3d'] = dict(path=str(path), sha256=inputs[str(path)])
        sources=[Path(__file__).resolve(),Path(sys.modules[SunRGBD40Protocol.__module__].__file__).resolve()]
        for split,path in [('train',args.train_info),('val',args.val_info)]:
            inputs[str(path.absolute())]=sha256(path)
            original=pickle.loads(path.read_bytes())
            if len(original)!=dict(train=5285,val=5050)[split]:raise ValueError('SUN export is not the full official split')
            group_dir=output/'groups'/split;group_dir.mkdir(parents=True)
            rows=[];ids[split]=set();stats=dict(scenes=0,points=0,groups=0,empty_gt=0,zero_extent_gt=0)
            if official is not None:
                stats.update(restored_instances=0, restored_scenes=0)
            for info in original:
                sid=f"{int(info['point_cloud']['lidar_idx']):06d}"
                if sid in ids[split]:raise ValueError('duplicate SUN scene ID')
                ids[split].add(sid)
                group_path=group_dir/(sid+'.bin')
                row=convert_info(info,protocol,root,group_path,args.voxel_size)
                if official is not None:
                    added = restore_v2_instances(row, official, protocol)
                    stats['restored_instances'] += added
                    stats['restored_scenes'] += int(added > 0)
                path_points=Path(row['lidar_points']['lidar_path'])
                inputs[str(path_points)]=sha256(path_points)
                points=np.fromfile(path_points,np.float32).reshape(-1,6)
                groups=voxel_groups(points,args.voxel_size);groups.tofile(group_path)
                verify_files(row);rows.append(row)
                inputs[str(group_path)]=sha256(group_path)
                stats['scenes']+=1;stats['points']+=len(points);stats['groups']+=int(groups.max())+1
                stats['empty_gt']+=not bool(row['instances'])
                stats['zero_extent_gt']+=sum(any(v==0 for v in i['bbox_3d'][3:6]) for i in row['instances'])
                if stats['scenes']%100==0:state['splits'][split]=dict(stats);save();print(split,stats['scenes'],flush=True)
            full[split]=rows;state['splits'][split]=stats;save()
        if ids['train'] & ids['val']:raise ValueError('SUN split identity overlap')
        for setting in SUN_CONFIGS:
            target=output/setting;target.mkdir();protocol=SunRGBD40Protocol(setting)
            for split,rows in full.items():
                rebound=deepcopy(rows)
                for row in rebound:row['ldmr_protocol_id']=protocol.identity
                path=target/(split+'.pkl')
                with path.open('xb') as stream:pickle.dump(dict(metainfo=dict(classes=protocol.names,
                    ldmr_protocol_id=protocol.identity),data_list=rebound),stream,protocol=pickle.HIGHEST_PROTOCOL)
                inputs[str(path)]=sha256(path)
        # Recheck input point payloads and original annotations after preparation.
        for path,digest in inputs.items():
            if sha256(path)!=digest:raise ValueError('SUN input changed during preparation: '+path)
        (output/'input_hashes.json').write_text(json.dumps(inputs,indent=2)+'\n')
        (output/'source_hashes.json').write_text(json.dumps({str(p):sha256(p) for p in sources},indent=2)+'\n')
        state['status']='complete';save()
    except BaseException as exc:
        state.update(status='failed',error=f'{type(exc).__name__}: {exc}');save();raise


if __name__=='__main__':
    main()

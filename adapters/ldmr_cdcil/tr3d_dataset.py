"""Native exports with reference revealed labels and per-entry partitions."""
import bisect
from pathlib import Path
import pickle
import numpy as np
from mmdet3d.datasets.builder import DATASETS
from mmdet3d.core.bbox import DepthInstance3DBoxes
from ldmr_tr3d.dataset import DatasetIncremental3DDataset
from ldmr_unidet3d.sequence import verify_hashes
from .contract import ORDER,stage_spec
from .learning_dynamics import scoring_protocol
from .labels import remap


def native_groups(payload):
    """Recover original entry populations, including separate S3DIS areas."""
    records=payload['records']
    by_name={Path(r['lidar_points']['lidar_path']).name:i for i,r in enumerate(records)}
    if len(by_name)!=len(records):raise ValueError('native scene basenames are ambiguous')
    verify_hashes(payload['annotations_sha256'],'TR3D native annotation')
    groups=[]
    for path in payload['annotations_sha256']:
        raw=pickle.loads(Path(path).read_bytes())
        infos=raw['data_list'] if isinstance(raw,dict) else raw
        names=[Path(i['lidar_points']['lidar_path']).name for i in infos]
        if any(name not in by_name for name in names):
            raise ValueError('native entry contains a scene absent from the export')
        groups.append([by_name[name] for name in names])
    flat=[i for group in groups for i in group]
    if sorted(flat)!=list(range(len(records))):
        raise ValueError('native entries must partition the exact exported population')
    return groups


@DATASETS.register_module()
class CDCILTR3DDataset(DatasetIncremental3DDataset):
    def __init__(self,ann_file,stage,pipeline,test_mode=False,pseudo_options=None,**kwargs):
        if kwargs:
            raise ValueError('aligned TR3D dataset does not accept historical overrides')
        self.stage=stage;self.spec=stage_spec(stage)
        super().__init__(ann_files=[ann_file],classes=self.spec['classes'],pipeline=pipeline,
            test_mode=test_mode,filter_empty_gt=False)
        if pseudo_options is not None:
            if test_mode or stage == 1:
                raise ValueError('pseudo targets require later-stage training data')
            from .tr3d_pseudo import load
            points=[r['lidar_points']['lidar_path'] for r in self.data_infos]
            self.pseudo=load(stage=stage,points=points,**pseudo_options)

    def load_annotations(self,unused):
        payload=pickle.loads(Path(self.ann_files[0]).read_bytes())
        protocol=scoring_protocol();domain=self.spec['dataset']
        if (payload.get('format_version')!=1 or payload.get('protocol_id')!=protocol.identity
                or payload.get('dataset')!=domain or payload.get('split')!=('val' if self.test_mode else 'train')
                or tuple(payload.get('global_classes',()))!=protocol.global_classes
                or {d:tuple(v) for d,v in payload.get('dataset_classes',{}).items()}!=protocol.classes
                or payload.get('coordinate_policy')!='native_depth_gravity; align ScanNet points only'):
            raise ValueError('export differs from native reference vocabulary/split/geometry')
        records=payload['records'];expected=self.spec['validation_scenes' if self.test_mode else 'train_scenes']
        if len(records)!=expected or len({r['sample_idx'] for r in records})!=expected:
            raise ValueError('TR3D export must contain the complete unique native population')
        self.groups=native_groups(payload)
        lengths=[len(g) if self.test_mode or self.stage==1 else int(len(g)*self.spec['partition']) for g in self.groups]
        self.ends=np.cumsum(lengths).tolist()
        if not self.test_mode and self.ends[-1]!=self.spec['samples_per_epoch']:
            raise ValueError('per-entry partition differs from the reference epoch length')
        self.protocol=protocol
        for row in records:
            if row['dataset']!=domain:raise ValueError('mixed native domains in stage export')
            labels=np.asarray(row['annos']['class'])
            if not np.isin(labels,protocol.local_to_global[domain]).all():
                raise ValueError('export contains non-native annotation labels')
            remap(labels,protocol.global_classes,self.CLASSES)
        return records

    def __len__(self):
        return self.ends[-1]

    def __getitem__(self,index):
        if not 0<=index<len(self):raise IndexError(index)
        if self.test_mode or self.stage==1:
            actual=index
        else:
            group=self.groups[bisect.bisect_right(self.ends,index)]
            actual=group[np.random.randint(0,len(group))]
        # Native partitions sample from the FULL group, not its first fraction.
        result=self.prepare_test_data(actual) if self.test_mode else self.prepare_train_data(actual)
        if result is None:raise ValueError('aligned TR3D pipeline discarded a native scene')
        return result

    def get_ann_info(self,index):
        ann=self.data_infos[index]['annos']
        boxes=np.asarray(ann['gt_boxes_upright_depth'],dtype=np.float32)
        labels=remap(np.asarray(ann['class']),self.protocol.global_classes,self.CLASSES)
        if (boxes.ndim!=2 or boxes.shape[1] not in (6,7) or len(boxes)!=len(labels)
                or not np.isfinite(boxes).all() or np.any(boxes[:,3:6]<0)):
            raise ValueError('invalid native gravity boxes')
        if boxes.shape[1]==6:boxes=np.column_stack((boxes,np.zeros(len(boxes),dtype=np.float32)))
        pseudo_count=0
        if self.pseudo is not None:
            from .tr3d_pseudo import merge
            boxes,labels,pseudo_count=merge(self.pseudo,self.stage,
                self.data_infos[index]['lidar_points']['lidar_path'],boxes,labels)
        return dict(dataset_pseudo_count=pseudo_count,gt_bboxes_3d=DepthInstance3DBoxes(boxes.copy(),box_dim=7,with_yaw=True,origin=(.5,.5,.5)),
            gt_labels_3d=labels,axis_align_matrix=ann['axis_align_matrix'].copy())

    def evaluate(self,*args,**kwargs):
        raise NotImplementedError('aligned TR3D requires unified pooled evaluation; historical domain averages are not valid')

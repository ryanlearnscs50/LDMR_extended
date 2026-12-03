"""Exact native saved-scene replay and extra batches for legacy TR3D.

Bank selection/LD receipts are validated by the caller. Current-domain sampling
and padding are unchanged; replay occupies additional full batches.
"""
from copy import deepcopy
from functools import partial
import math
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset,Sampler,DistributedSampler,DataLoader
from mmcv.parallel import collate
from mmdet3d.datasets import build_dataset
from mmdet3d.datasets.builder import DATASETS
from .contract import stage_spec
from .contexts import replay_context,replay_to_stage
from .tr3d_dataset import CDCILTR3DDataset
from .tr3d_configuration import seed_worker
from .ldmr_method import exposure


@DATASETS.register_module()
class CDCILTR3DReplaySource(CDCILTR3DDataset):
    def __init__(self,target_stage,context,**kwargs):
        stage=kwargs['stage'];domain=stage_spec(stage)['dataset']
        if (context!=replay_context(domain,stage,'revealed') or stage>=target_stage
                or kwargs.get('test_mode') or kwargs.get('pseudo_options')):
            raise ValueError('replay source needs exact earlier native GT context')
        self.replay_target_stage=target_stage;self.replay_context=deepcopy(context)
        kwargs=deepcopy(kwargs)
        for step in kwargs['pipeline']:
            if 'Pseudo' in step['type']:raise ValueError('saved replay cannot carry pseudo targets')
            if step['type']=='DefaultFormatBundle3D':step['class_names']=stage_spec(target_stage)['classes']
        super().__init__(**kwargs)

    def get_ann_info(self,index):
        result=super().get_ann_info(index)
        result['gt_labels_3d']=replay_to_stage(result['gt_labels_3d'],self.replay_context,self.replay_target_stage)
        return result


@DATASETS.register_module()
class CDCILTR3DReplayDataset(Dataset):
    def __init__(self,current,replay_templates,seats,stage):
        if stage==1 or not seats:raise ValueError('later-stage replay needs saved seats')
        self.stage=stage;self.current=build_dataset(current);self.current_size=len(self.current)
        if self.current_size!=stage_spec(stage)['samples_per_epoch']:
            raise ValueError('current native partition differs')
        self.CLASSES=self.current.CLASSES;self.children=[];lookup={}
        for template in replay_templates:
            child=build_dataset(template)
            if not isinstance(child,CDCILTR3DReplaySource) or child.replay_target_stage!=stage:
                raise ValueError('replay template target differs')
            child_id=len(self.children);self.children.append(child)
            for index,row in enumerate(child.data_infos):
                path=str(Path(row['lidar_points']['lidar_path']).resolve())
                if path in lookup:raise ValueError('duplicate replay source scene')
                lookup[path]=(child_id,index,child.replay_context)
        self.records=[];self.replay_ids=[]
        for seat in seats:
            if set(seat)!={'lidar_path','context'}:raise ValueError('saved seat needs exact path and context')
            path=str(Path(seat['lidar_path']).resolve())
            if path not in lookup or path in self.replay_ids:raise ValueError('missing or duplicate saved scene')
            child,index,context=lookup[path]
            if seat['context']!=context:raise ValueError('saved vocabulary differs from source template')
            self.records.append((child,index,path));self.replay_ids.append(path)
        exposure(stage,len(seats))

    def __len__(self):return self.current_size+len(self.records)

    def __getitem__(self,index):
        if not 0<=index<len(self):raise IndexError(index)
        if index<self.current_size:return self.current[index]
        child,native,path=self.records[index-self.current_size]
        # Deliberately bypass random native per-entry partition indexing.
        result=self.children[child].prepare_train_data(native)
        if result is None:raise ValueError('replay pipeline discarded a selected scene')
        if str(Path(result['img_metas'].data['pts_filename']).resolve())!=path:
            raise ValueError('replay pipeline replaced a selected scene')
        return result


class TR3DExtraReplaySampler(Sampler):
    def __init__(self,dataset,rank,world_size=2,seed=0):
        if world_size!=2 or rank not in (0,1):raise ValueError('replay exposure requires two ranks')
        self.dataset=dataset;self.rank=rank;self.seed=seed;self.epoch=0;self.review_k=-1
        self.ids=list(dataset.replay_ids);self.size=dataset.current_size
        if len(set(self.ids))!=len(self.ids) or len(dataset)!=self.size+len(self.ids):
            raise ValueError('replay dataset identity differs')
        if self.size!=stage_spec(dataset.stage)['samples_per_epoch']:raise ValueError('current exposure differs')
        self.allocation=exposure(dataset.stage,len(self.ids))
        self.current=DistributedSampler(range(self.size),num_replicas=2,rank=rank,
            shuffle=True,seed=seed,drop_last=False)
        self.weights=torch.ones(len(self.ids),dtype=torch.double)

    def set_epoch(self,epoch):
        if type(epoch) is not int or epoch<0:raise ValueError('invalid epoch')
        self.epoch=epoch;self.current.set_epoch(epoch)

    def update_review(self,weights_by_id,review_k):
        if type(review_k) is not int or review_k!=self.review_k+1 or set(weights_by_id)!=set(self.ids):
            raise ValueError('review needs next boundary and exact saved identities')
        values=[weights_by_id[p] for p in self.ids]
        if any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or v<1 for v in values):
            raise ValueError('review weights must be finite and at least one')
        self.weights=torch.tensor(values,dtype=torch.double);self.weights/=self.weights.max()
        self.review_k=review_k
        return dict(review_k=review_k,weights_by_id=dict(weights_by_id),exposure=self.allocation)

    def __len__(self):return len(self.current)+self.allocation['replay_padded_draws']//2

    def __iter__(self):
        generator=torch.Generator().manual_seed(self.seed+9000+100*self.dataset.stage+self.review_k+1)
        count=len(self.ids);draws=list(range(count))
        draws+=torch.multinomial(self.weights,self.allocation['replay_padded_draws']-count,
            replacement=True,generator=generator).tolist()
        order=torch.randperm(len(draws),generator=torch.Generator().manual_seed(self.seed+self.epoch)).tolist()
        memory=[self.size+draws[i] for i in order][self.rank::2]
        return iter(memory+list(self.current))


def build_replay_loader(dataset,rank,seed=0,workers=2):
    sampler=TR3DExtraReplaySampler(dataset,rank,seed=seed)
    return DataLoader(dataset,batch_size=4,sampler=sampler,num_workers=workers,drop_last=False,
        collate_fn=partial(collate,samples_per_gpu=4),
        worker_init_fn=partial(seed_worker,workers=workers,rank=rank,seed=seed),persistent_workers=workers>0)

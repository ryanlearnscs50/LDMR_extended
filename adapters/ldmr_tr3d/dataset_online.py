"""TR3D dataset replay, continuous online LD and original LDMR reviewing.

Retains the legacy detector, optimizer, epoch runner and original sampling
policy. The main-process sampler supplies membership to unchanged worker data.
"""
from contextlib import contextmanager
from copy import deepcopy
import json
from pathlib import Path
import pickle
import random

import numpy as np
import torch
from torch.utils.data import DataLoader, Sampler
from mmcv.parallel import MMDataParallel
from mmcv.runner import HOOKS, RUNNERS, Hook, EpochBasedRunner
from mmcv.runner.checkpoint import save_checkpoint
from mmdet3d.apis import single_gpu_test
from mmdet3d.core.bbox import DepthInstance3DBoxes, Box3DMode
from mmdet3d.datasets import build_dataset, build_dataloader
from mmdet3d.datasets.builder import DATASETS

from .dataset import DatasetIncremental3DDataset
from .hooks import DatasetIncrementalTR3DHook
from ldmr_unidet3d.collection import context_digest
from ldmr_unidet3d.dataset_protocol import DatasetIncrementalProtocol
from ldmr_unidet3d.dataset_learning_dynamics import (DatasetLDProtocol,
    measure_dataset_scene, score_dataset_design2, dataset_review_weights, dataset_review_indices)
from ldmr_unidet3d.reviewing import review_boundaries
from ldmr_unidet3d.sequence import sha256, verify_hashes
from ldmr_unidet3d.trajectories import make_snapshot, write_snapshot


@contextmanager
def isolated_measurement(model):
    modes = [(module, module.training) for module in model.modules()]
    cpu, numpy_state, python_state = torch.get_rng_state(), np.random.get_state(), random.getstate()
    cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
    try:
        model.eval()
        with torch.inference_mode():
            yield
    finally:
        for module, mode in modes:
            module.training = mode
        torch.set_rng_state(cpu)
        np.random.set_state(numpy_state)
        random.setstate(python_state)
        if cuda is not None:
            torch.cuda.set_rng_state_all(cuda)


@DATASETS.register_module()
class DatasetLDMRTR3DReplay(DatasetIncremental3DDataset):
    def __init__(self, replay_ann_files, replay_seats, stage, review_seed=200, **kwargs):
        if kwargs.get('test_mode', False) or kwargs.get('filter_empty_gt', True):
            raise ValueError('LDMR training retains exact seats including native empty GT')
        super().__init__(**kwargs)
        self.stage = stage
        self.review_seed = review_seed
        current = self.protocol.current_dataset(stage)
        if any(r['dataset'] != current for r in self.data_infos):
            raise ValueError('LDMR current annotations include another domain')
        requested = {(r['scene_id'],r['save_stage']) for r in replay_seats}
        if len(requested) != len(replay_seats) or (stage > 1) != bool(requested):
            raise ValueError('LDMR replay requires exact preceding bank identities')
        for sid,saved in requested:
            if type(saved) is not int or not 1 <= saved < stage:
                raise ValueError('LDMR replay contains current/future stage')
        old, found = [], set()
        for path in replay_ann_files:
            payload = pickle.loads(Path(path).read_bytes())
            if (payload['protocol_id'] != self.protocol.identity or payload['split'] != 'train'
                    or tuple(payload['global_classes']) != self.protocol.global_classes):
                raise ValueError('LDMR replay requires matching native training exports')
            for row in payload['records']:
                matching = [(sid,saved) for sid,saved in requested if sid == row['sample_idx']]
                if not matching:
                    continue
                key = matching[0]
                if key in found or row['dataset'] != self.protocol.current_dataset(key[1]):
                    raise ValueError('duplicate or wrong native saved-domain replay seat')
                found.add(key)
                old.append((row,key[1]))
        if found != requested:
            raise ValueError('saved bank seats missing from native training exports')
        self.ldmr_records = [dict(sample_idx=r['sample_idx'],dataset=current,is_replay=False,
            replay_from_stage=stage,lidar_path=r['lidar_points']['lidar_path']) for r in self.data_infos]
        for row,saved in old:
            self.data_infos.append(deepcopy(row))
            self.ldmr_records.append(dict(sample_idx=row['sample_idx'],dataset=row['dataset'],is_replay=True,
                replay_from_stage=saved,lidar_path=row['lidar_points']['lidar_path']))
        if len({r['sample_idx'] for r in self.data_infos}) != len(self.data_infos):
            raise ValueError('duplicate current/replay scene')
        self._set_group_flag()

    def __getitem__(self,index):
        # Custom3DDataset normally refetches a different row after failure. That
        # invalidates saved-seat coverage and must not occur in LDMR training.
        result = self.prepare_train_data(index)
        if result is None:
            raise ValueError('native TR3D pipeline dropped an LDMR sampler-selected seat')
        return result


class DatasetTR3DReviewSampler(Sampler):
    def __init__(self, repeated, batch_size, seed):
        self.dataset = repeated.dataset
        if not isinstance(self.dataset, DatasetLDMRTR3DReplay):
            raise ValueError('online LDMR needs the exact native replay dataset')
        self.repeats,self.batch_size,self.seed = repeated.times,batch_size,seed
        self.indices = list(range(len(self.dataset)))
        self.epoch,self.review_k = 0,-1

    def __len__(self):
        count = len(self.indices)*self.repeats
        return ((count+self.batch_size-1)//self.batch_size)*self.batch_size

    def __iter__(self):
        # Retain RepeatDataset exposure and the legacy sampler's batch padding.
        indices = [i+repeat*len(self.dataset) for repeat in range(self.repeats) for i in self.indices]
        order = torch.randperm(len(indices),generator=torch.Generator().manual_seed(self.seed+self.epoch)).tolist()
        indices = [indices[i] for i in order]
        padding = len(self)-len(indices)
        if padding:
            indices.extend((indices*((padding+len(indices)-1)//len(indices)))[:padding])
        return iter(indices)

    def update_review(self,snapshots,steps):
        keys = {(r['sample_idx'],r['replay_from_stage']) for r in self.dataset.ldmr_records}
        if any({(s['scene_id'],s['save_stage']) for s in snapshot['seats']} != keys for snapshot in snapshots):
            raise ValueError('TR3D reviewing measurements do not cover the exact pool')
        weights = dataset_review_weights(snapshots,self.dataset.protocol,steps)['weights_by_uid']
        self.review_k += 1
        indices,debug = dataset_review_indices(self.dataset.ldmr_records,weights,seed=self.seed,
            stage=self.dataset.stage,review_k=self.review_k)
        self.indices = list(indices)
        return dict(review_k=self.review_k,steps=list(steps),weights_by_uid=weights,indices=self.indices,debug=debug)


@RUNNERS.register_module()
class DatasetLDMRTR3DRunner(EpochBasedRunner):
    """Use the original continuous epoch loop with a review-aware sampler."""
    def run(self,data_loaders,workflow,**kwargs):
        if len(data_loaders) != 1 or workflow != [('train',1)]:
            raise ValueError('TR3D online LDMR requires one continuous training loader')
        original = data_loaders[0]
        self.ldmr_sampler = DatasetTR3DReviewSampler(original.dataset,original.batch_size,
            getattr(original.dataset.dataset,'review_seed',200))
        loader = DataLoader(original.dataset,batch_size=original.batch_size,
            sampler=self.ldmr_sampler,num_workers=original.num_workers,
            collate_fn=original.collate_fn,pin_memory=original.pin_memory,
            worker_init_fn=original.worker_init_fn,
            persistent_workers=original.persistent_workers,drop_last=False)
        self.ldmr_loader = loader
        return super().run([loader],workflow,**kwargs)

    def train(self,data_loader,**kwargs):
        self.ldmr_sampler.epoch = self.epoch
        return super().train(data_loader,**kwargs)


@HOOKS.register_module()
class DatasetLDMRTR3DHook(Hook):
    def __init__(self,context_path,context_sha256,training_config,seed=200):
        self.path,self.digest = str(context_path),context_sha256
        self.training_config,self.seed = training_config,seed
        self.snapshots,self.artifacts,self.checkpoints,self.reviews = [],{},{},{}

    def verify(self):
        verify_hashes({self.path:self.digest},'TR3D LD context')
        for key in ('inputs','sources'):
            verify_hashes(self.context[key],'TR3D online LD '+key)

    def before_run(self,runner):
        verify_hashes({self.path:self.digest},'TR3D LD context')
        self.context = json.loads(Path(self.path).read_text())
        self.protocol = DatasetIncrementalProtocol(self.context['dataset_classes'])
        self.sampler = runner.ldmr_sampler
        self.dataset = self.sampler.dataset
        if self.protocol.identity != self.dataset.protocol.identity:
            raise ValueError('TR3D native replay protocol differs from LD plan')
        self.stage = self.dataset.stage
        self.steps = review_boundaries(runner.max_epochs)
        expected = {(s['scene_id'],s['save_stage']):s['lidar_path'] for s in self.context['seats']}
        actual = {(r['sample_idx'],r['replay_from_stage']):r['lidar_path'] for r in self.dataset.ldmr_records}
        if (expected != actual or len(expected) != len(self.context['seats'])
                or self.context['stage'] != self.stage or self.context['expected_steps'] != self.steps):
            raise ValueError('TR3D LD plan must cover the complete native training pool')
        self.context.update(training_config=self.training_config,review_seed=self.sampler.seed,
            review_pool=[dict(sample_idx=r['sample_idx'],is_replay=r['is_replay'],
                replay_from_stage=r['replay_from_stage']) for r in self.dataset.ldmr_records])
        self.verify()
        self.output = Path(runner.work_dir)/'dataset_ld'
        self.output.mkdir(exist_ok=False)
        (self.output/'context.json').write_text(json.dumps(self.context,indent=2,allow_nan=False)+'\n')
        self.measurement_sha256 = context_digest(self.context)
        self.artifacts['context.json'] = sha256(self.output/'context.json')
        self.model = runner.model.module if hasattr(runner.model,'module') else runner.model
        DatasetIncrementalTR3DHook(self.protocol.identity,self.stage,
            self.training_config['load_from']).before_run(runner)
        item = deepcopy(self.training_config['data']['test'])
        item.update(ann_files=self.context['training_exports'],test_mode=True,filter_empty_gt=False)
        # This dataset's test pipeline loads points/alignment only. No GT
        # targets enter the live detector during observations.
        self.inference = build_dataset(item)
        by_id = {r['sample_idx']:r for r in self.inference.data_infos}
        self.inference.data_infos = [by_id[s['scene_id']] for s in self.context['seats']]
        self.loader = build_dataloader(self.inference,samples_per_gpu=1,workers_per_gpu=0,dist=False,shuffle=False)
        self._measure(runner,0)

    def _measure(self,runner,epoch):
        self.verify()
        if epoch != self.steps[len(self.snapshots)]:
            raise ValueError('TR3D online measurement boundary skipped or repeated')
        path = self.output/f'epoch_{epoch}.pth'
        if path.exists():raise ValueError('TR3D online measurement exists')
        save_checkpoint(self.model,str(path),meta=dict(epoch=epoch,
            dataset_incremental_protocol_id=self.protocol.identity,dataset_incremental_stage=self.stage,
            dataset_initialized_from_stage=self.stage-1))
        digest = sha256(path)
        self.checkpoints[str(path.resolve())] = digest
        saved = torch.load(path,map_location='cpu')['state_dict']
        mask = getattr(self.model.head,'evaluation_classes_mask',None)
        seen = {self.protocol.global_classes.index(n) for n in self.protocol.seen_classes(self.stage)}
        try:
            with isolated_measurement(self.model):
                self.model.head.evaluation_classes_mask = [i in seen for i in range(len(self.protocol.global_classes))]
                random.seed(self.seed);np.random.seed(self.seed);torch.manual_seed(self.seed)
                predictions = single_gpu_test(runner.model,self.loader)
        finally:
            self.model.head.evaluation_classes_mask = mask
        if len(predictions) != len(self.context['seats']):
            raise ValueError('TR3D online inference dropped native scenes')
        if any(not torch.equal(v.detach().cpu(),saved[k]) for k,v in self.model.state_dict().items()):
            raise ValueError('TR3D LD inference changed the live detector')
        measured = []
        for seat,result in zip(self.context['seats'],predictions):
            box = result['boxes_3d']
            prediction = dict(boxes=torch.cat((box.gravity_center,box.tensor[:,3:]),dim=1).cpu().numpy(),
                labels=result['labels_3d'].cpu().numpy(),scores=result['scores_3d'].cpu().numpy())
            gt = np.asarray(seat['boxes'],dtype=np.float32)
            gt = gt.reshape(-1,gt.shape[-1] if gt.size else 6)
            measured.append(measure_dataset_scene(prediction,gt,np.asarray(seat['labels'],dtype=np.int64),
                protocol=self.protocol,stage=self.stage,scene_id=seat['scene_id'],save_stage=seat['save_stage'],
                box_type_3d=DepthInstance3DBoxes,box_mode_3d=Box3DMode.DEPTH))
        self.verify()
        verify_hashes({str(path):digest},'TR3D observation checkpoint')
        snapshot = make_snapshot(measured,protocol=DatasetLDProtocol(self.protocol),stage=self.stage,step=epoch,
            checkpoint_sha256=digest,measurement_sha256=self.measurement_sha256,q_metric='f1')
        name = f'snapshot_{epoch}.json'
        self.artifacts[name] = write_snapshot(self.output/name,snapshot,DatasetLDProtocol(self.protocol))
        self.snapshots.append(snapshot)
        if epoch and epoch < self.steps[-1] and self.stage > 1:
            receipt = self.sampler.update_review(self.snapshots,self.steps[:len(self.snapshots)])
            name = f'review_{epoch}.json'
            (self.output/name).write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n')
            self.reviews[name] = sha256(self.output/name)

    def after_train_epoch(self,runner):
        epoch = runner.epoch+1
        if epoch in self.steps:self._measure(runner,epoch)

    def after_run(self,runner):
        if [s['step'] for s in self.snapshots] != self.steps:
            raise ValueError('TR3D online training ended without all measurements')
        scores = score_dataset_design2(self.snapshots,self.protocol,self.steps)
        (self.output/'scores.json').write_text(json.dumps(scores,indent=2,allow_nan=False)+'\n')
        self.artifacts['scores.json'] = sha256(self.output/'scores.json')
        self.verify()
        verify_hashes(self.checkpoints,'TR3D observation checkpoints')
        verify_hashes({str(self.output/n):h for n,h in self.artifacts.items()},'TR3D LD artifacts')
        if self.reviews:verify_hashes({str(self.output/n):h for n,h in self.reviews.items()},'TR3D review receipts')
        complete = dict(status='complete',measurement_sha256=self.measurement_sha256,
            artifacts=self.artifacts,checkpoints=self.checkpoints,steps=self.steps,
            seats=len(self.context['seats']),diagnostic_scene_limit=None,online_reviews=self.reviews)
        with (self.output/'complete.json').open('x') as stream:
            json.dump(complete,stream,indent=2,allow_nan=False);stream.write('\n')

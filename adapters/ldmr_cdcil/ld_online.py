"""Distributed online LD observation with an independent uniform inference model.

All ranks measure disjoint native seats, gather exact coverage, and compute the
same original LD-drop weights. The probe receives live student tensors but never
shares training targets, model attributes, optimizer state or RNG consumption.
"""
from copy import deepcopy
import json
from pathlib import Path
import random
import numpy as np
import torch
from mmengine.dataset import pseudo_collate
from mmengine.hooks import Hook
from mmdet3d.registry import HOOKS, MODELS
import ldmr_unidet3d.transforms  # register annotation-free superpoint compaction
from mmdet3d.structures import DepthInstance3DBoxes, Box3DMode
from ldmr_unidet3d.dataset_online import DatasetLDObserver, isolated_measurement
from ldmr_unidet3d.dataset_geometry import validate_geometry_sample
from ldmr_unidet3d.dataset_learning_dynamics import (DatasetLDProtocol, dataset_review_weights,
                                                   score_dataset_design2)
from ldmr_unidet3d.sequence import sha256, verify_hashes
from ldmr_unidet3d.collection import context_digest
from ldmr_unidet3d.trajectories import make_snapshot, write_snapshot
from .contract import ORDER, PROTOCOL_ID
from .labels import remap
from .ld_context import validate_context
from .learning_dynamics import measure_scene, scoring_protocol, review_weights_for_paths
from .method_inference import model_config
from .replay_sampling import CDCILExtraReplaySampler


class AlignedLDObserver(DatasetLDObserver):
    def __init__(self, context, *, allow_diagnostic=False):
        validate_context(context, context['stage'], allow_diagnostic=allow_diagnostic)
        super().__init__(context)

    def measure(self, live_model):
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        world = torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1
        stage = self.context['stage']; measured = []
        cfg, prediction = model_config(stage, ORDER[:stage])
        if prediction != self.context['prediction_context']:
            raise ValueError('LD probe routing differs from sealed context')
        with isolated_measurement(live_model):
            probe = MODELS.build(cfg)
            try:
                # Native spconv state_dict metadata travels with this mapping.
                probe.load_state_dict(live_model.state_dict(), strict=True)
                expected, actual = live_model.state_dict(), probe.state_dict()
                if set(expected) != set(actual) or any(not torch.equal(expected[k].cpu(), actual[k].cpu()) for k in actual):
                    raise ValueError('LD probe differs from live student tensors')
                probe.to(next(live_model.parameters()).device).eval().requires_grad_(False)
                for index in range(rank, len(self.datasets), world):
                    seat, dataset = self.context['seats'][index], self.datasets[index]
                    seed = self.context['seed'] + index
                    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
                    sample = dataset[0]; validate_geometry_sample(sample)
                    if sample['data_samples'].lidar_path != seat['lidar_path']:
                        raise ValueError('LD probe loaded the wrong saved scene')
                    batch = probe.data_preprocessor(pseudo_collate([sample]), training=False)
                    result = probe(**batch, mode='predict')[0].pred_instances_3d
                    pred = dict(boxes=torch.cat((result.bboxes_3d.gravity_center,
                        result.bboxes_3d.tensor[:,3:]),1).cpu().numpy(),
                        labels=result.labels_3d.cpu().numpy(),scores=result.scores_3d.cpu().numpy())
                    ctx = seat['target_context']
                    labels = remap(np.asarray(seat['labels'],dtype=np.int64),
                                   self.protocol.global_classes,ctx['source_classes'])
                    boxes = np.asarray(seat['boxes'],dtype=np.float32).reshape(-1,seat['box_dim'])
                    measured.append(measure_scene(pred,prediction,boxes,labels,ctx,stage=stage,
                        scene_id=seat['scene_id'],box_type_3d=DepthInstance3DBoxes,box_mode_3d=Box3DMode.DEPTH))
            finally:
                del probe
        if world > 1:
            shards = [None] * world
            torch.distributed.all_gather_object(shards, measured)
            measured = [seat for shard in shards for seat in shard]
        # Matcher output uses scene_id/save_stage, the same canonical seat keys.
        expected = {(s['scene_id'],s['save_stage']) for s in self.context['seats']}
        if len(measured) != len(expected) or {(s['scene_id'],s['save_stage']) for s in measured} != expected:
            raise ValueError('distributed LD observation has missing or duplicate seats')
        return sorted(measured,key=lambda s:(s['save_stage'],s['scene_id']))



@HOOKS.register_module()
class AlignedLDReviewHook(Hook):
    priority = 'LOWEST'

    def __init__(self, context_path, context_sha256, allow_diagnostic=False, diagnostic_steps=None):
        self.path, self.expected_hash = str(Path(context_path).resolve()), context_sha256
        self.allow_diagnostic, self.diagnostic_steps = allow_diagnostic, diagnostic_steps
        if diagnostic_steps is not None and not allow_diagnostic:
            raise ValueError('short LD schedules are diagnostic only')
        self.snapshots, self.artifacts, self.checkpoints, self.reviews = [], {}, {}, {}
        self.observer = None

    def _verify(self):
        verify_hashes({self.path:self.expected_hash},'aligned LD context')
        for key in ('sources','inputs'): verify_hashes(self.context[key],'aligned LD '+key)

    def before_train(self, runner):
        verify_hashes({self.path:self.expected_hash},'aligned LD context')
        self.context = json.loads(Path(self.path).read_text())
        self.stage = self.context['stage']
        validate_context(self.context,self.stage,allow_diagnostic=self.allow_diagnostic)
        self.steps = self.context['expected_steps']
        if self.diagnostic_steps is not None:
            if (self.context['diagnostic_scene_limit'] is None or len(self.diagnostic_steps)<2
                    or any(type(x) is not int or x<0 for x in self.diagnostic_steps)
                    or self.diagnostic_steps[0]!=0 or sorted(set(self.diagnostic_steps))!=self.diagnostic_steps):
                raise ValueError('invalid explicitly diagnostic observation schedule')
            self.steps = list(self.diagnostic_steps)
        if runner.epoch != 0 or runner.iter != 0 or runner.max_epochs != self.steps[-1]:
            raise ValueError('LD requires a fresh continuous stage matching its observation schedule')
        self.rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        self.sampler = runner.train_dataloader.sampler
        if self.stage > 1:
            if not isinstance(self.sampler,CDCILExtraReplaySampler):
                raise ValueError('aligned reviewing requires the extra-memory sampler')
            expected = {s['lidar_path'] for s in self.context['seats'] if s['save_stage']<self.stage}
            if self.sampler.stage != self.stage or expected != set(self.sampler.replay_ids):
                raise ValueError('LD measured replay differs from native sampler seats')
        if self.context['diagnostic_scene_limit'] is None:
            from .contract import stage_spec
            expected_steps = (self.sampler.exposure()['optimizer_steps_per_epoch'] if self.stage>1
                              else stage_spec(self.stage)['steps_per_epoch'])
            if (not torch.distributed.is_initialized() or torch.distributed.get_world_size()!=2
                    or runner.train_dataloader.batch_size!=4 or len(runner.train_dataloader)!=expected_steps):
                raise ValueError('full LD training exposure differs from aligned current plus replay batches')
        self.context = deepcopy(self.context)
        # Keep the immutable plan's full schedule; diagnostic runtime is explicit.
        self.context['expected_steps'] = self.steps
        self.context['training_config'] = runner.cfg.to_dict()
        self.context['online_plan_sha256'] = self.expected_hash
        self.context['review_seed'] = self.sampler.seed
        self.context['replay_exposure'] = self.sampler.exposure() if self.stage>1 else None
        self.context['replay_ids'] = list(self.sampler.replay_ids) if self.stage>1 else []
        self._verify()
        self.output = Path(runner.work_dir)/'aligned_ld'
        if self.rank==0:
            self.output.mkdir(exist_ok=False)
            (self.output/'context.json').write_text(json.dumps(self.context,indent=2,allow_nan=False)+'\n')
        if torch.distributed.is_initialized(): torch.distributed.barrier()
        # Canonicalize config tuples/int keys before hashing persisted context.
        self.context = json.loads((self.output/'context.json').read_text())
        self.digest = context_digest(self.context)
        self.model = runner.model.module if hasattr(runner.model,'module') else runner.model
        plan = json.loads(Path(self.path).read_text())
        with isolated_measurement(self.model):
            self.observer = AlignedLDObserver(plan,allow_diagnostic=self.allow_diagnostic)
        try:
            self._measure(runner,0)
        except BaseException:
            self.observer.close(); raise

    def _measure(self, runner, epoch):
        self._verify()
        if epoch != self.steps[len(self.snapshots)]:
            raise ValueError('LD observation boundary skipped or repeated')
        path = self.output/f'epoch_{epoch}.pth'
        if self.rank==0:
            if path.exists(): raise ValueError('LD observation checkpoint already exists')
            torch.save(dict(state_dict=self.model.state_dict(),meta=dict(
                cdcil_protocol_id=PROTOCOL_ID,cdcil_stage=self.stage,cdcil_method='ldmr_observation',
                epoch=epoch,iter=runner.iter,analysis_only=self.context['diagnostic_scene_limit'] is not None,
                measurement_context_sha256=self.digest)),path)
        if torch.distributed.is_initialized(): torch.distributed.barrier()
        checkpoint_digest = sha256(path)
        measured = self.observer.measure(self.model)
        # Verify probes did not mutate the live detector, including BN buffers.
        saved = torch.load(path,map_location='cpu')['state_dict']
        if any(not torch.equal(v.detach().cpu(),saved[k]) for k,v in self.model.state_dict().items()):
            raise ValueError('LD probe changed live model tensors')
        self._verify()
        verify_hashes({str(path):checkpoint_digest},'aligned LD observation checkpoint')
        self.checkpoints[str(path)] = checkpoint_digest
        snapshot = make_snapshot(measured,protocol=DatasetLDProtocol(scoring_protocol()),
            stage=self.stage,step=epoch,checkpoint_sha256=checkpoint_digest,
            measurement_sha256=self.digest,q_metric='f1')
        self.snapshots.append(snapshot)
        if self.rank==0:
            name=f'snapshot_{epoch}.json'
            self.artifacts[name]=write_snapshot(self.output/name,snapshot,DatasetLDProtocol(scoring_protocol()))
        if epoch and epoch<self.steps[-1] and self.stage>1:
            prefix=self.steps[:len(self.snapshots)]
            weights=review_weights_for_paths(self.snapshots,self.context,prefix)
            receipt=self.sampler.update_review(weights,review_k=len(self.reviews))
            receipt.update(steps=prefix,measurement_sha256=self.digest)
            if torch.distributed.is_initialized():
                all_receipts=[None]*torch.distributed.get_world_size()
                torch.distributed.all_gather_object(all_receipts,receipt)
                if any(r!=receipt for r in all_receipts): raise ValueError('ranks disagree on LD reviewing')
            name=f'review_{epoch}.json'
            if self.rank==0:
                (self.output/name).write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n')
            if torch.distributed.is_initialized(): torch.distributed.barrier()
            self.reviews[name]=sha256(self.output/name)

    def after_train_epoch(self, runner):
        if runner.epoch+1 in self.steps:
            try: self._measure(runner,runner.epoch+1)
            except BaseException:
                self.observer.close(); raise

    def after_train(self, runner):
        try:
            if [s['step'] for s in self.snapshots]!=self.steps:
                raise ValueError('LD stage ended before all measurements')
            scores=score_dataset_design2(self.snapshots,scoring_protocol(),self.steps)
            self._verify()
            verify_hashes(self.checkpoints,'aligned LD checkpoints')
            if self.rank==0:
                (self.output/'scores.json').write_text(json.dumps(scores,indent=2,allow_nan=False)+'\n')
                self.artifacts.update({n:sha256(self.output/n) for n in ('context.json','scores.json')})
                verify_hashes({str(self.output/n):h for n,h in self.artifacts.items()},'aligned LD artifacts')
                if self.reviews:
                    verify_hashes({str(self.output/n):h for n,h in self.reviews.items()},'aligned LD reviews')
                complete=dict(status='complete',cdcil_protocol_id=PROTOCOL_ID,
                    measurement_sha256=self.digest,artifacts=self.artifacts,checkpoints=self.checkpoints,
                    steps=self.steps,seats=len(self.context['seats']),diagnostic_scene_limit=self.context['diagnostic_scene_limit'],
                    aligned_reviews=self.reviews)
                with (self.output/'complete.json').open('x') as stream: json.dump(complete,stream,indent=2,allow_nan=False)
        finally:
            if self.observer is not None: self.observer.close()

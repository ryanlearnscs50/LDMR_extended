"""Legacy MMCV online observation/review hooks for aligned TR3D."""
from copy import deepcopy
import json
from pathlib import Path
import torch
from mmcv.runner import Hook, HOOKS
from .tr3d_ld import TR3DLDObserver,validate_context,isolated_measurement
from .tr3d_replay import TR3DExtraReplaySampler
from .contract import PROTOCOL_ID
from .learning_dynamics import scoring_protocol,review_weights_for_paths
from ldmr_unidet3d.dataset_learning_dynamics import DatasetLDProtocol,score_dataset_design2
from ldmr_unidet3d.sequence import sha256,verify_hashes
from ldmr_unidet3d.collection import context_digest
from ldmr_unidet3d.trajectories import make_snapshot,write_snapshot


@HOOKS.register_module()
class TR3DLDReviewHook(Hook):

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

    def before_train_epoch(self, runner):
        if self.observer is None:
            self._start(runner)

    def _start(self, runner):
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
        self.sampler = runner.data_loader.sampler
        if self.stage > 1:
            if not isinstance(self.sampler,TR3DExtraReplaySampler):
                raise ValueError('aligned reviewing requires the extra-memory sampler')
            expected = {s['lidar_path'] for s in self.context['seats'] if s['save_stage']<self.stage}
            if self.sampler.dataset.stage != self.stage or expected != set(self.sampler.ids):
                raise ValueError('LD measured replay differs from native sampler seats')
        if self.context['diagnostic_scene_limit'] is None:
            from .contract import stage_spec
            expected_steps = (self.sampler.allocation['steps_per_epoch'] if self.stage>1
                              else stage_spec(self.stage)['steps_per_epoch'])
            if (not torch.distributed.is_initialized() or torch.distributed.get_world_size()!=2
                    or runner.data_loader.batch_size!=4 or len(runner.data_loader)!=expected_steps):
                raise ValueError('full LD training exposure differs from aligned current plus replay batches')
        self.context = deepcopy(self.context)
        # Keep the immutable plan's full schedule; diagnostic runtime is explicit.
        self.context['expected_steps'] = self.steps
        self.context['training_config'] = runner.cfg.to_dict()
        self.context['online_plan_sha256'] = self.expected_hash
        self.context['review_seed'] = self.sampler.seed
        self.context['replay_exposure'] = self.sampler.allocation if self.stage>1 else None
        self.context['replay_ids'] = list(self.sampler.ids) if self.stage>1 else []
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
            self.observer = TR3DLDObserver(plan,allow_diagnostic=self.allow_diagnostic)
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
                cdcil_protocol_id=PROTOCOL_ID,cdcil_detector='tr3d',cdcil_stage=self.stage,cdcil_method='ldmr_observation',
                epoch=epoch,iter=runner.iter,analysis_only=self.context['diagnostic_scene_limit'] is not None,
                measurement_context_sha256=self.digest)),path)
        if torch.distributed.is_initialized(): torch.distributed.barrier()
        checkpoint_digest = sha256(path)
        local_state = {k:v.detach().cpu().clone() for k,v in self.model.state_dict().items()}
        measured = self.observer.measure(self.model)
        # Verify probes did not mutate the live detector, including BN buffers.
        saved = local_state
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

    def after_run(self, runner):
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
                complete=dict(status='complete',cdcil_protocol_id=PROTOCOL_ID,detector='tr3d',
                    measurement_sha256=self.digest,artifacts=self.artifacts,checkpoints=self.checkpoints,
                    steps=self.steps,seats=len(self.context['seats']),diagnostic_scene_limit=self.context['diagnostic_scene_limit'],
                    aligned_reviews=self.reviews)
                with (self.output/'complete.json').open('x') as stream: json.dump(complete,stream,indent=2,allow_nan=False)
            # All ranks consume this receipt immediately after runner.run returns.
            if torch.distributed.is_initialized(): torch.distributed.barrier()
        finally:
            if self.observer is not None: self.observer.close()

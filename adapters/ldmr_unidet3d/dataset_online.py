"""Native online LD observation at original reviewing boundaries.

Fixed geometry is prepared with collect_dataset_ld.py --preflight-only and externally
pinned by SHA256. Inference keeps annotations outside the detector and restores
training flags and random generators, including on failure.
"""
from contextlib import contextmanager
from copy import deepcopy
import json
from pathlib import Path
import pickle
import random
import sys
import tempfile

import numpy as np
import torch
from mmengine.dataset import pseudo_collate
from mmengine.hooks import Hook
from mmengine.model import is_model_wrapper
from mmdet3d.registry import HOOKS
from mmdet3d.structures import DepthInstance3DBoxes, Box3DMode

from .collection import context_digest
from .dataset_collection import persisted_measurement_context
from .dataset_geometry import geometry_dataset, validate_geometry_sample
from .dataset_learning_dynamics import (DatasetLDProtocol, measure_dataset_scene,
    score_dataset_design2)
from .dataset_protocol import DatasetIncrementalProtocol
from .dataset_replay_host import DatasetLDMRReviewSampler
from .reviewing import review_boundaries
from .sequence import sha256, verify_hashes
from .trajectories import make_snapshot, write_snapshot


@contextmanager
def isolated_measurement(model):
    """LD probes must not consume training RNG or change mixed module modes."""
    modes = [(m, m.training) for m in model.modules()]
    cpu, numpy_state, python_state = torch.get_rng_state(), np.random.get_state(), random.getstate()
    # Do not initialize CUDA merely to run CPU contract checks.
    cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
    try:
        model.eval()
        with torch.inference_mode():
            yield
    finally:
        for module, training in modes:
            module.training = training
        torch.set_rng_state(cpu)
        np.random.set_state(numpy_state)
        random.setstate(python_state)
        if cuda is not None:
            torch.cuda.set_rng_state_all(cuda)


class DatasetLDObserver:
    """Actual model predictions against sealed native geometry and saved GT."""
    def __init__(self, context):
        self.context = context
        self.protocol = DatasetIncrementalProtocol(context['dataset_classes'])
        if context['protocol_id'] != self.protocol.identity:
            raise ValueError('online LD context protocol mismatch')
        if len(context['geometry']) != len(context['seats']):
            raise ValueError('online LD geometry/seat coverage differs')
        self.temporary = tempfile.TemporaryDirectory(prefix='dataset_online_ld_')
        self.datasets = []
        for index, (seat, geometry) in enumerate(zip(context['seats'], context['geometry'])):
            if geometry['lidar_path'] != seat['lidar_path']:
                raise ValueError('online LD geometry differs from native saved seat')
            # Reject targets before constructing any inference pipeline.
            if set(geometry) - {'lidar_points', 'lidar_path', 'super_pts_path', 'axis_align_matrix'}:
                raise ValueError('online LD geometry contains annotation targets')
            geometry = deepcopy(geometry)
            if 'axis_align_matrix' in geometry:
                geometry['axis_align_matrix'] = np.asarray(geometry['axis_align_matrix'])
            manifest = Path(self.temporary.name)/f'geometry_{index}.pkl'
            with manifest.open('wb') as stream:
                pickle.dump(dict(metainfo={}, data_list=[geometry]), stream)
            self.datasets.append(geometry_dataset(manifest,
                context['inference_pipelines'][seat['dataset']]))

    def close(self):
        self.temporary.cleanup()

    def measure(self, model):
        measured = []
        protocol = self.protocol
        with isolated_measurement(model):
            for index, (seat, dataset) in enumerate(zip(self.context['seats'], self.datasets)):
                seed = self.context['seed'] + index
                random.seed(seed)
                np.random.seed(seed)
                torch.manual_seed(seed)
                sample = dataset[0]
                validate_geometry_sample(sample)
                if sample['data_samples'].lidar_path != seat['lidar_path']:
                    raise ValueError('online inference loaded the wrong native scene')
                batch = model.data_preprocessor(pseudo_collate([sample]), training=False)
                result = model(**batch, mode='predict')[0].pred_instances_3d
                ids = np.asarray(protocol.local_to_global[seat['dataset']])
                labels = result.labels_3d.detach().cpu().numpy()
                if labels.dtype.kind not in 'iu' or np.any(labels < 0) or np.any(labels >= len(ids)):
                    raise ValueError('native online prediction labels outside saved-domain projection')
                prediction = dict(boxes=torch.cat((result.bboxes_3d.gravity_center,
                    result.bboxes_3d.tensor[:, 3:]), dim=1).detach().cpu().numpy(),
                    labels=ids[labels], scores=result.scores_3d.detach().cpu().numpy())
                # Empty native GT retains a valid shape; the matcher needs no
                # yaw for an empty target set.
                gt = np.asarray(seat['boxes'], dtype=np.float32)
                gt = gt.reshape(-1, gt.shape[-1] if gt.size else 6)
                measured.append(measure_dataset_scene(prediction, gt,
                    np.asarray(seat['labels'], dtype=np.int64), protocol=protocol,
                    stage=self.context['stage'], scene_id=seat['scene_id'],
                    save_stage=seat['save_stage'], box_type_3d=DepthInstance3DBoxes,
                    box_mode_3d=Box3DMode.DEPTH))
        return measured


@HOOKS.register_module()
class DatasetLDReviewHook(Hook):
    """Measure epoch zero and review boundaries without replacing the Runner.

    Measurements use all current candidates and all saved bank seats. A partial
    or diagnostic context cannot silently stand in for the actual training pool.
    The optimizer and scheduler stay in the native continuous epoch loop.
    """
    priority = 'LOWEST'

    def __init__(self, context_path, context_sha256, classes, epochs,
                 output_subdir='dataset_ld', allow_diagnostic=False):
        self.context_path = str(Path(context_path).resolve())
        self.context_sha256 = context_sha256
        self.protocol = DatasetIncrementalProtocol(classes)
        self.steps = review_boundaries(epochs)
        if self.steps != sorted(set(self.steps)) or self.steps[-1] != epochs:
            raise ValueError('online LD needs distinct original review boundaries')
        if Path(output_subdir).name != output_subdir or output_subdir in ('', '.', '..'):
            raise ValueError('online LD output must be a local subdirectory')
        self.output_subdir = output_subdir
        self.allow_diagnostic = allow_diagnostic
        self.snapshots, self.checkpoints, self.artifacts, self.reviews = [], {}, {}, {}
        self.observer = None

    def _verify(self):
        if hasattr(self, '_context_file_sha256'):
            verify_hashes({str(self.output/'context.json'): self._context_file_sha256}, 'online LD fixed context')
        verify_hashes({self.context_path: self.context_sha256}, 'online LD plan')
        for key in ('inputs', 'sources'):
            verify_hashes(self.context[key], 'online LD '+key)

    def before_train(self, runner):
        if runner.epoch != 0 or runner.iter != 0 or runner.max_epochs != self.steps[-1]:
            raise ValueError('online LD requires a fresh complete stage schedule')
        self.sampler = runner.train_dataloader.sampler
        if not isinstance(self.sampler, DatasetLDMRReviewSampler):
            raise ValueError('online LD requires the actual replay review sampler')
        dataset = self.sampler.dataset
        if dataset.protocol.identity != self.protocol.identity:
            raise ValueError('online LD sampler protocol differs from plan')
        verify_hashes({self.context_path: self.context_sha256}, 'online LD plan')
        self.context = json.loads(Path(self.context_path).read_text())
        if (self.context['protocol_id'] != self.protocol.identity
                or self.context['stage'] != dataset.stage
                or self.context.get('expected_steps') not in ([], self.steps)
                or self.context.get('q_metric') != 'f1' or self.context.get('iou_thr') != .25
                or self.context.get('eps') != 1e-9):
            raise ValueError('online LD measurement plan differs from training protocol')
        if self.context.get('diagnostic_scene_limit') is not None and not self.allow_diagnostic:
            raise ValueError('diagnostic online LD context needs explicit acceptance')
        seats = {(s['scene_id'], s['save_stage']): s['lidar_path'] for s in self.context['seats']}
        actual = {(r['sample_idx'], r['replay_from_stage']): r['lidar_path'] for r in dataset.ldmr_records}
        if len(seats) != len(self.context['seats']) or seats != actual:
            raise ValueError('online LD plan must cover the exact native training pool')
        self.context = deepcopy(self.context)
        self.context.update(expected_steps=self.steps, dataset_classes=self.protocol.classes,
            online_plan_sha256=self.context_sha256, review_seed=self.sampler.seed,
            review_pool=[dict(sample_idx=r['sample_idx'], is_replay=r['is_replay'],
                replay_from_stage=r['replay_from_stage']) for r in dataset.ldmr_records])
        # Bind the code actually executing the hook as well as the native
        # preparation sources. Older preflight contexts remain inputs, not a
        # substitute for the current runtime implementation.
        adapter_root = Path(__file__).resolve().parents[1]
        runtime_sources = list(adapter_root.rglob('*.py'))
        repo_root = adapter_root.parent
        runtime_sources += [repo_root/name for name in (
            'mmdet3d/core/evaluation/scene_class_stats.py',
            'mmdet3d/utils/learning_dynamics_scoring.py',
            'mmdet3d/utils/reviewing_sampling.py',
            'tools/incremental_scene/reviewing_ld.py',
            'configs/incremental/scannet/tr3d_dynamic_head_s5_scene_memory_ld_design2_reviewing.py')]
        runtime_sources += [Path(module.__file__) for name,module in tuple(sys.modules.items())
            if name.startswith('unidet3d') and getattr(module, '__file__', None)
            and str(module.__file__).endswith('.py')]
        self.context['sources'].update({str(p.resolve()): sha256(p) for p in runtime_sources})
        self.context['training_config'] = runner.cfg.to_dict()
        self.context = persisted_measurement_context(self.context)
        self._verify()
        self.output = Path(runner.work_dir)/self.output_subdir
        self.output.mkdir(exist_ok=False)
        (self.output/'context.json').write_text(json.dumps(self.context, indent=2, allow_nan=False)+'\n')
        self._context_file_sha256 = sha256(self.output/'context.json')
        self.digest = context_digest(self.context)
        self.model = runner.model.module if is_model_wrapper(runner.model) else runner.model
        # Validate the native loaded state before recording initialization.
        from .dataset_host import DatasetIncrementalCheckpointHook
        DatasetIncrementalCheckpointHook(self.protocol.identity, dataset.stage,
            runner.cfg.get('load_from')).before_train(runner)
        try:
            with isolated_measurement(self.model):
                self.observer = DatasetLDObserver(self.context)
            self._measure(runner, 0)
        except BaseException:
            if self.observer is not None:
                self.observer.close()
            raise

    def _measure(self, runner, epoch):
        self._verify()
        if epoch != self.steps[len(self.snapshots)]:
            raise ValueError('online LD boundary skipped or repeated')
        path = self.output/f'epoch_{epoch}.pth'
        if path.exists():
            raise ValueError('online LD measurement checkpoint already exists')
        # The native Runner invokes protocol checkpoint hooks and captures the
        # actual live detector. No optimizer reinitialization occurs here.
        runner.save_checkpoint(str(self.output), filename=path.name,
            save_optimizer=False, save_param_scheduler=False, meta=dict(epoch=epoch,
                dataset_incremental_protocol_id=self.protocol.identity,
                dataset_incremental_stage=self.context['stage'],
                dataset_initialized_from_stage=self.context['stage']-1))
        digest = sha256(path)
        self.checkpoints[str(path.resolve())] = digest
        from .dataset_host import validate_dataset_checkpoint
        checkpoint = torch.load(path, map_location='cpu')
        validate_dataset_checkpoint(checkpoint, self.model.state_dict(),
            self.protocol.identity, self.context['stage'])
        measured = self.observer.measure(self.model)
        if any(not torch.equal(value.detach().cpu(), checkpoint['state_dict'][key])
               for key, value in self.model.state_dict().items()):
            raise ValueError('online LD inference changed live detector state')
        del checkpoint
        self._verify()
        verify_hashes({str(path): digest}, 'online LD live checkpoint')
        snapshot = make_snapshot(measured, protocol=DatasetLDProtocol(self.protocol),
            stage=self.context['stage'], step=epoch, checkpoint_sha256=digest,
            measurement_sha256=self.digest, q_metric='f1')
        name = f'snapshot_{epoch}.json'
        self.artifacts[name] = write_snapshot(self.output/name, snapshot, DatasetLDProtocol(self.protocol))
        self.snapshots.append(snapshot)
        # The last measurement is for selection, not another training segment.
        if epoch and epoch < self.steps[-1] and self.context['stage'] > 1:
            receipt = self.sampler.update_review(self.snapshots,
                self.steps[:len(self.snapshots)], review_k=len(self.reviews))
            review_path = self.output/f'review_{epoch}.json'
            review_path.write_text(json.dumps(receipt, indent=2, allow_nan=False)+'\n')
            self.reviews[review_path.name] = sha256(review_path)

    def after_train_epoch(self, runner):
        epoch = runner.epoch + 1
        if epoch in self.steps:
            try:
                self._measure(runner, epoch)
            except BaseException:
                if self.observer is not None:
                    self.observer.close()
                raise

    def after_train(self, runner):
        try:
            if [s['step'] for s in self.snapshots] != self.steps:
                raise ValueError('online LD training ended without all planned measurements')
            scores = score_dataset_design2(self.snapshots, self.protocol, self.steps)
            (self.output/'scores.json').write_text(json.dumps(scores, indent=2, allow_nan=False)+'\n')
            self.artifacts.update({n: sha256(self.output/n) for n in ('context.json','scores.json')})
            self._verify()
            verify_hashes(self.checkpoints, 'online LD checkpoints')
            verify_hashes({str(self.output/n): h for n,h in self.artifacts.items()}, 'online LD artifacts')
            if self.reviews:
                verify_hashes({str(self.output/n): h for n,h in self.reviews.items()}, 'online LD reviews')
            complete = dict(status='complete', measurement_sha256=self.digest,
                artifacts=self.artifacts, checkpoints=self.checkpoints,
                steps=self.steps, seats=len(self.context['seats']),
                diagnostic_scene_limit=self.context.get('diagnostic_scene_limit'),
                online_reviews=self.reviews)
            with (self.output/'complete.json').open('x') as stream:
                json.dump(complete, stream, indent=2, allow_nan=False)
                stream.write('\n')
        finally:
            if self.observer is not None:
                self.observer.close()

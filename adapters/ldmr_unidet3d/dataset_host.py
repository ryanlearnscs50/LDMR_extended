"""Modern-runtime registration for native dataset increments."""
import json
from pathlib import Path

import torch
from mmengine.hooks import Hook
from mmengine.model import is_model_wrapper
from mmdet3d.registry import HOOKS, MODELS, DATASETS
from mmengine.dataset import BaseDataset

from .host import LDMRUniDet3D
from .dataset_protocol import native_dataset_from_path
from .checkpoints import validate_state_metadata
from .sequence import sha256
from . import dataset_transforms
from unidet3d.encoder import UniDet3DEncoder, _bbox_pred_to_bbox
from unidet3d.scannet_dataset import ScanNetDetDataset
from unidet3d.s3dis_dataset import S3DISSegDetDataset
from unidet3d.multiscan_dataset import MultiScan_
from unidet3d.rscan_dataset import ThreeRScan_
from unidet3d.scannetpp_dataset import Scannetpp_
from unidet3d.arkitscenes_dataset import ARKitScenesOfflineDataset


class _IncrementalIndexMixin:
    def __getitem__(self, index):
        # Native joint-training loaders replace requested indices with random
        # draws. Incremental/review samplers must control the actual scene.
        return BaseDataset.__getitem__(self, index)


@DATASETS.register_module()
class IncrementalScanNet(_IncrementalIndexMixin, ScanNetDetDataset):
    pass


@DATASETS.register_module()
class IncrementalS3DIS(_IncrementalIndexMixin, S3DISSegDetDataset):
    pass


@DATASETS.register_module()
class IncrementalMultiScan(_IncrementalIndexMixin, MultiScan_):
    pass


@DATASETS.register_module()
class Incremental3RScan(_IncrementalIndexMixin, ThreeRScan_):
    pass


@DATASETS.register_module()
class IncrementalScanNetPP(_IncrementalIndexMixin, Scannetpp_):
    pass


@DATASETS.register_module()
class IncrementalARKitScenes(_IncrementalIndexMixin, ARKitScenesOfflineDataset):
    pass


@MODELS.register_module()
class DatasetIncrementalEncoder(UniDet3DEncoder):
    """Keep native parameters/forward; add old-only rows during training.

    _forward_head follows the pinned UniDet3D implementation with only the
    class-index lookup changed. Evaluation retains the original native rows.
    """
    def __init__(self, training_datasets_classes=None, **kwargs):
        super().__init__(**kwargs)
        classes = sorted(set(n for group in kwargs['datasets_classes'] for n in group))
        groups = training_datasets_classes or kwargs['datasets_classes']
        if len(groups) != len(self.datasets):
            raise ValueError('training class groups must match native dataset slots')
        self.training_cls_idxs = [[classes.index(n) for n in group] + [-1] for group in groups]

    def _forward_head(self, feats, sp_centers, datasets_names):
        cls_preds, pred_bboxes = [], []
        groups = self.training_cls_idxs if self.training else self.datasets_cls_idxs
        for feat, centers, dataset in zip(feats, sp_centers, datasets_names):
            norm_query = self.out_norm(feat)
            index = self.datasets.index(dataset)
            ids = norm_query.new_tensor(groups[index]).long()
            cls_preds.append(self.outs_cls(norm_query)[:, ids])
            boxes = self.out_bboxes(norm_query)
            if not self.angles[index]:
                boxes = boxes[:, :6]
            pred_bboxes.append(_bbox_pred_to_bbox(centers, boxes))
        return cls_preds, pred_bboxes


@MODELS.register_module()
class DatasetIncrementalUniDet3D(LDMRUniDet3D):
    def get_dataset(self, lidar_path):
        return native_dataset_from_path(lidar_path, self.decoder.datasets)

    def get_targets(self, points, gt_bboxes, topk):
        # Two official ScanNet training scenes have no detection GT. They are
        # valid negative examples; the native distance path otherwise reduces
        # min() over an empty box axis. Keep its nonempty behavior verbatim.
        if not len(gt_bboxes):
            return points.new_zeros((0, len(points)), dtype=torch.bool)
        return super().get_targets(points, gt_bboxes, topk)


def validate_dataset_checkpoint(checkpoint, expected, protocol_id, stage, method=None):
    meta = checkpoint.get('meta', {})
    if (meta.get('dataset_incremental_protocol_id') != protocol_id
            or type(meta.get('dataset_incremental_stage')) is not int
            or meta['dataset_incremental_stage'] != stage):
        raise ValueError('dataset checkpoint protocol or stage mismatch')
    if method and meta.get('dataset_incremental_method') != method:
        raise ValueError('dataset checkpoint method mismatch')
    state = checkpoint.get('state_dict', {})
    if set(state) != set(expected):
        raise ValueError('dataset checkpoint tensor schema mismatch')
    validate_state_metadata(state, expected)
    for key, value in state.items():
        if (value.shape != expected[key].shape or value.dtype != expected[key].dtype
                or not torch.isfinite(value).all()):
            raise ValueError(f'invalid dataset checkpoint tensor: {key}')


@HOOKS.register_module()
class DatasetIncrementalCheckpointHook(Hook):
    def __init__(self, protocol_id, stage, checkpoint_path=None, joint=False, method=None):
        self.protocol_id, self.stage = protocol_id, stage
        self.checkpoint_path = checkpoint_path
        if joint and (stage != 6 or checkpoint_path is not None):
            raise ValueError("joint initialization must be fresh and cover six domains")
        self.joint = joint
        self.method = method

    def before_train(self, runner):
        if self.stage == 1 or self.joint:
            return
        checkpoint = torch.load(self.checkpoint_path, map_location='cpu')
        model = runner.model.module if is_model_wrapper(runner.model) else runner.model
        actual = model.state_dict()
        validate_dataset_checkpoint(checkpoint, actual, self.protocol_id, self.stage - 1, self.method)
        for key, value in actual.items():
            if not torch.equal(value.detach().cpu(), checkpoint['state_dict'][key].detach().cpu()):
                raise ValueError(f'dataset initialization not loaded exactly: {key}')
        (Path(runner.work_dir) / 'loaded_initialization.json').write_text(json.dumps(
            dict(stage=self.stage, protocol_id=self.protocol_id, matched_tensors=len(actual),
                 loaded_state_exact=True, checkpoint_sha256=sha256(self.checkpoint_path)), indent=2) + '\n')

    def before_save_checkpoint(self, runner, checkpoint):
        checkpoint.setdefault('meta', {}).update(dataset_incremental_protocol_id=self.protocol_id,
            dataset_incremental_stage=self.stage)
        if self.method:
            checkpoint['meta']['dataset_incremental_method'] = self.method


@HOOKS.register_module()
class DatasetLDInitializationHook(Hook):
    """Optional real epoch-zero measurement checkpoint after native loading.

    Enables standalone LD collection without fabricating initialization from a
    later optimizer update. It does not change training or turn on LDMR.
    """
    priority = 'LOW'

    def __init__(self, protocol_id, stage, checkpoint_path=None):
        self.protocol_id, self.stage = protocol_id, stage
        self.checkpoint_path = checkpoint_path

    def before_train(self, runner):
        if runner.epoch != 0 or runner.iter != 0:
            raise ValueError('dataset LD initialization must precede optimizer updates')
        path = Path(runner.work_dir)/'initialization.pth'
        if path.exists():
            raise ValueError('dataset LD initialization already exists')
        # Reuse the exact loaded-weight check even if hook ordering changes.
        DatasetIncrementalCheckpointHook(self.protocol_id, self.stage,
            self.checkpoint_path).before_train(runner)
        runner.save_checkpoint(runner.work_dir, filename=path.name,
            save_optimizer=False, save_param_scheduler=False, meta=dict(epoch=0,
                dataset_incremental_protocol_id=self.protocol_id,
                dataset_incremental_stage=self.stage,
                dataset_initialized_from_stage=self.stage-1,
                dataset_initialization_source_sha256=(sha256(self.checkpoint_path)
                    if self.checkpoint_path else None)))


# Registration only; existing FT/pseudo configs do not enable replay.
from . import dataset_replay_host
from . import dataset_online

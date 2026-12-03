"""CPU doubles for the public dataset stage processes used by the driver test.

The real CLI parsers, configs, native teacher geometry, checkpoint hooks, bank
updates, and final audit run. The small model produces empty predictions and the
runner only saves a checkpoint. No optimizer step or GPU call is needed.
"""
import os
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

sys.argv = sys.argv[1:]
tool = Path(sys.argv[0])
sys.path[:0] = [str(tool.parents[1]), os.environ['UNIDET3D_ROOT']]

import torch
from mmengine.runner import Runner
from mmdet3d.registry import DATASETS, MODELS
from mmdet3d.structures import DepthInstance3DBoxes
from ldmr_unidet3d.dataset_host import DatasetIncrementalCheckpointHook


class FixtureDetector(torch.nn.Module):
    def __init__(self, config):
        super().__init__()
        self.register_buffer('value', torch.tensor([.5]))
        domains = config['decoder']['datasets']
        self.decoder = SimpleNamespace(datasets=domains, datasets_cls_idxs=[[] for _ in domains],
                                       angles=list(config['decoder']['angles']))

    def cuda(self):
        return self

    def data_preprocessor(self, batch, training):
        return batch

    def forward(self, inputs, data_samples, mode):
        assert mode == 'predict' and len(inputs['points']) == len(data_samples) == 1
        predictions = SimpleNamespace(labels_3d=torch.empty(0, dtype=torch.long),
            scores_3d=torch.empty(0), bboxes_3d=DepthInstance3DBoxes(torch.empty((0, 6)),
            box_dim=6, with_yaw=False))
        return [SimpleNamespace(pred_instances_3d=predictions)]


class FixtureDataset:
    def __init__(self, config):
        self.root = Path(config['data_root'])
        self.ann_file = self.root / 'train.pkl'
        self.point = self.root / ('val.bin' if config.get('test_mode') else 'points.bin')

    def __len__(self):
        return 1

    def get_data_info(self, index):
        return dict(lidar_points=dict(lidar_path=str(self.point)), lidar_path=str(self.point),
                    super_pts_path=str(self.root / 'groups.bin'))

    def __getitem__(self, index):
        return self.get_data_info(index)


class FixtureConcat:
    def __init__(self, templates):
        self.datasets = [FixtureDataset(config) for config in templates]

    def __len__(self):
        return len(self.datasets)


class CheckpointOnlyRunner:
    def __init__(self, cfg):
        self.model = FixtureDetector(cfg.model)
        self.cfg = cfg
        self.work_dir = cfg.work_dir
        if cfg.load_from:
            self.model.load_state_dict(torch.load(cfg.load_from, map_location='cpu')['state_dict'])

    def train(self):
        cfg = self.cfg
        hook = DatasetIncrementalCheckpointHook(cfg.dataset_incremental.protocol_id,
                                                cfg.dataset_incremental.stage, cfg.load_from,
                                                method=cfg.custom_hooks[-1]['method'])
        hook.before_train(self)
        checkpoint = dict(state_dict=self.model.state_dict(), optimizer={'state': {}},
                          meta=dict(epoch=cfg.train_cfg.max_epochs))
        hook.before_save_checkpoint(self, checkpoint)
        torch.save(checkpoint, Path(self.work_dir) / f'epoch_{cfg.train_cfg.max_epochs}.pth')

    def val(self):
        return {'fixture': 0.0}


def build_fixture_dataset(config):
    if 'datasets' in config:
        return FixtureConcat(config['datasets'])
    dataset = FixtureDataset(config)
    # S3DIS has multiple area templates. The fixture contains one area.
    if dataset.root.name == 's3dis' and 'Area_1' not in str(config['ann_file']):
        return EmptyArea(dataset)
    return dataset


class EmptyArea(FixtureDataset):
    def __init__(self, child):
        self.__dict__.update(vars(child))

    def __len__(self):
        return 0


MODELS.build = FixtureDetector
DATASETS.build = build_fixture_dataset
Runner.from_cfg = CheckpointOnlyRunner
runpy.run_path(str(tool), run_name='__main__')

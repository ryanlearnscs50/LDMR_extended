"""Verify the actual loaded TR3D weights before incremental training begins."""
import json
from pathlib import Path

import torch
from mmcv.runner import HOOKS, Hook
from ldmr_unidet3d.sequence import sha256


@HOOKS.register_module()
class DatasetIncrementalTR3DHook(Hook):
    def __init__(self, protocol_id, stage, checkpoint_path=None, joint=False):
        self.protocol_id, self.stage, self.checkpoint_path = protocol_id, stage, checkpoint_path
        if joint and (stage != 6 or checkpoint_path is not None):
            raise ValueError("joint initialization must be fresh and cover six domains")
        self.joint = joint

    def before_run(self, runner):
        if self.stage == 1 or self.joint:
            return
        checkpoint = torch.load(self.checkpoint_path, map_location='cpu')
        meta = checkpoint.get('meta', {})
        if (meta.get('dataset_incremental_protocol_id') != self.protocol_id
                or meta.get('dataset_incremental_stage') != self.stage - 1):
            raise ValueError('TR3D dataset checkpoint protocol/stage mismatch')
        model = runner.model.module if hasattr(runner.model, 'module') else runner.model
        actual, expected = model.state_dict(), checkpoint['state_dict']
        if set(actual) != set(expected):
            raise ValueError('TR3D dataset checkpoint tensor schema differs')
        for name, value in actual.items():
            if not torch.isfinite(value).all() or not torch.equal(value.detach().cpu(), expected[name].cpu()):
                raise ValueError(f'TR3D did not load preceding weights exactly: {name}')
        (Path(runner.work_dir)/'loaded_initialization.json').write_text(json.dumps(dict(
            protocol_id=self.protocol_id, stage=self.stage, matched_tensors=len(actual),
            loaded_state_exact=True, checkpoint_sha256=sha256(self.checkpoint_path)), indent=2)+'\n')

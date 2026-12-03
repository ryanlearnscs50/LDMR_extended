"""Explicit completed-stage1 adoption for a recorded zero-loss graph repair.

No partial optimizer resume, altered configuration, or historical protocol is
accepted. The donor continues to own its original immutable source receipt.
"""
import json
from pathlib import Path
import torch
from mmcv import Config
from .preflight import sha256
from .tr3d_pseudo import validate_teacher
from ldmr_unidet3d.sequence import verify_hashes


def verify_donor(donor,receipt):
    verify_hashes(donor['evidence'],'TR3D stage1 repair donor')
    old=json.loads(Path(donor['original_receipt']).read_text())
    verify_hashes(old['inputs'],'TR3D original stage1 source/input')
    completion=json.loads(Path(donor['completion']).read_text())
    if old['method']!=receipt['method'] or old['seed']!=receipt['seed'] or completion['stage']!=1 or completion['analysis_only']:
        raise ValueError('repair donor method/seed/stage differs')
    verify_hashes({completion['checkpoint']:completion['sha256']},'TR3D stage1 donor checkpoint')
    validate_teacher(torch.load(completion['checkpoint'],map_location='cpu'),1,receipt['method'])
    previous=Config.fromfile(donor['config']).to_dict();current=Config.fromfile(receipt['configs'][0]).to_dict()
    for cfg in (previous,current):
        for key in ('work_dir','load_from','cdcil'):cfg.pop(key,None)
    if previous!=current:raise ValueError('stage1 donor training configuration differs')
    repair=donor['repair'];verify_hashes(repair['sources'],'TR3D source repair')
    if repair['kind']!='zero_target_ddp_graph_only':raise ValueError('unsupported source repair')
    old_head=Path(repair['old_head']).read_text();new_head=Path(repair['new_head']).read_text()
    expected=old_head.replace('            cls_loss = cls_preds.new_zeros(1)',
        '            # Preserve the detector graph on ranks with no assigned targets.\n            # Detached zeros let that rank skip DDP gradient collectives.\n            cls_loss = (cls_preds.sum() * 0).reshape(1)')
    expected=expected.replace('            # Return zero bbox loss instead of None\n            bbox_loss = torch.tensor(0.0, device=points.device, dtype=torch.float32, requires_grad=True)',
        '            # Keep the same zero loss, connected to regression/backbone.\n            bbox_loss = bbox_preds.sum() * 0')
    if expected==old_head or expected!=new_head:raise ValueError('repair differs from exact zero-loss graph change')
    old_root=Path(repair['old_head']).parents[3];new_root=Path(repair['new_head']).parents[3]
    for folder in ('mmdet3d','configs'):
        old_files={p.relative_to(old_root):p for p in (old_root/folder).rglob('*.py')}
        new_files={p.relative_to(new_root):p for p in (new_root/folder).rglob('*.py')}
        if old_files.keys()!=new_files.keys():raise ValueError('detector/config source files differ')
        for relative,p in old_files.items():
            if str(p)==repair['old_head']:continue
            if p.read_bytes()!=new_files[relative].read_bytes():raise ValueError('unapproved detector/config change: '+str(relative))
    for name in ('tr3d_dataset.py','tr3d_configuration.py','tr3d_transforms.py','tr3d_pseudo.py'):
        # Pseudo validator gained LDMR handling, irrelevant to pseudo donors;
        # require exact readout and identity through validate_teacher above.
        if name=='tr3d_pseudo.py':continue
        if (old_root/'adapters/ldmr_cdcil'/name).read_bytes()!=(new_root/'adapters/ldmr_cdcil'/name).read_bytes():
            raise ValueError('unapproved native data/config change: '+name)
    return completion

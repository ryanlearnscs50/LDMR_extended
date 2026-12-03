"""The one-model rule, enforced at evaluation time.

A method is evaluated by loading **exactly one checkpoint** (the chain's last
stage) into a model that contains exactly one network. Bundling one model per
stage and selecting among them at test time is not one model; sharing most
parameters and saving one model with some optional components is.

What is refused:
* model-config keys that name another checkpoint (``teacher_ckpt``,
  ``teacher_model``, ``pairs``, ...);
* checkpoint files that contain a second model — any ``teacher.*`` key (a
  distillation teacher saved inside the student checkpoint: strip it before
  evaluating), or live adapter keys (``lora_`` / ``parametrizations``), which
  mmengine's ``strict=False`` load would silently ignore;
* a checkpoint whose classification head width does not match the stage
  being evaluated (|revealed(k)| + 1 rows).

Training-time use of earlier stages (teachers, anchors, replay buffers,
pseudo labels) is not affected.

``INCREMENTAL_ANALYSIS_ONLY=1`` downgrades every refusal to a recorded
waiver; ``eval_stage`` stamps it into the result as ``analysis_only`` with
the reasons, so such a row is never mistaken for a method row.

    from .eval_guard import assert_single_snapshot
    waiver = assert_single_snapshot(cfg, ckpt, stage=6)   # raises, or returns None/dict
"""
import os
import os.path as osp

ENV_WAIVER = 'INCREMENTAL_ANALYSIS_ONLY'

#: model-config keys that name, or widen the swap into, another checkpoint
FOREIGN_CKPT_KEYS = (
    'pairs',
    'cls_share',
    'mix',
    'teacher_ckpt',
    'teacher_model',
    'extra_swap_prefixes',
    'swap_input_proj',
)

TEACHER_PREFIX = 'teacher.'
ADAPTER_TOKENS = ('lora_', 'parametrizations')


class NotOneModel(AssertionError):
    """Raised when an evaluation would read more than one model."""


def _waived():
    return os.environ.get(ENV_WAIVER, '') not in ('', '0', 'false', 'False')


def _ckpt_state_dict(ckpt):
    import torch
    obj = torch.load(ckpt, map_location='cpu')
    if isinstance(obj, dict) and 'state_dict' in obj:
        return obj['state_dict'], obj.get('meta') or {}
    return (obj if isinstance(obj, dict) else {}), {}


def inspect(cfg, ckpt, stage=None, manifest=None):
    """Return the list of one-model violations. Empty list means clean."""
    bad = []
    model = (cfg.get('model') if hasattr(cfg, 'get') else None) or {}

    for k in FOREIGN_CKPT_KEYS:
        if model.get(k):
            bad.append(f"model config carries {k!r}, which names or widens the "
                       f"swap into another checkpoint")

    if ckpt and osp.exists(ckpt):
        sd, meta = _ckpt_state_dict(ckpt)
        teacher = [k for k in sd if k.startswith(TEACHER_PREFIX)]
        if teacher:
            bad.append(f"{osp.basename(ckpt)} carries {len(teacher)} "
                       f"{TEACHER_PREFIX}* keys of {len(sd)} — a second model "
                       f"travels inside the file")
        adapters = [k for k in sd if any(t in k for t in ADAPTER_TOKENS)]
        if adapters:
            bad.append(f"{osp.basename(ckpt)} carries {len(adapters)} live "
                       f"adapter keys — merge them first; mmengine's "
                       f"strict=False load would hide them")
        if stage is not None:
            from .manifest import get_manifest
            m = manifest or get_manifest()
            want = len(m.revealed(stage)) + 1
            key = 'decoder.outs_cls.2.weight'
            if key in sd and sd[key].shape[0] != want:
                bad.append(
                    f"{osp.basename(ckpt)} head is {sd[key].shape[0]} rows, "
                    f"but stage {stage} needs |revealed({stage})|+1 = {want} "
                    f"— this is not the chain's checkpoint for that stage")
    return bad


def assert_single_snapshot(cfg, ckpt, stage=None, manifest=None):
    """Returns None when clean, a waiver report when waived; raises
    `NotOneModel` otherwise, naming every violation."""
    bad = inspect(cfg, ckpt, stage=stage, manifest=manifest)
    if not bad:
        return None
    if _waived():
        return dict(analysis_only=True, reasons=bad, waiver=ENV_WAIVER)
    lines = '\n'.join(f'  - {b}' for b in bad)
    raise NotOneModel(
        'this evaluation would read more than one model:\n' + lines +
        f'\n\nIf this is deliberately an analysis row (an oracle bound, a '
        f'union of detectors), set {ENV_WAIVER}=1; the result will be '
        f'stamped analysis_only=true with these reasons.')


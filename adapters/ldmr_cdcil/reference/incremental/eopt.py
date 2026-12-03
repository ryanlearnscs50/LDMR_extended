"""Loader for the frozen per-stage epoch schedule (eopt_schedule.json).

'eopt' gives each continual stage (2..6) the epoch budget in the JSON
(256 / 160 / 160 / 96 / 160 for Order 1); stage 1 is the full 512-epoch
ScanNet base, which this repository ships as a checkpoint. Runs trained on
this schedule are labelled sched=EOPT in their metadata; a fixed 256-epoch
horizon is labelled sched=256.
"""
import json
import os.path as osp

REPO = osp.dirname(osp.dirname(osp.abspath(__file__)))
PATH = osp.join(REPO, 'incremental', 'eopt_schedule.json')
FULL_EPOCHS = 256


def load_schedule():
    with open(PATH) as f:
        payload = json.load(f)
    sched = {int(k): int(v) for k, v in payload['schedule'].items()}
    for k, v in sched.items():
        assert 2 <= k <= 6 and 96 <= v <= 256 and v % 32 == 0, (k, v)
    return sched


def stage_epochs(stage, sched_name='eopt'):
    """Epochs for a stage under a named schedule.

    '256'  — full horizon everywhere.
    'eopt' — per-stage schedule from eopt_schedule.json (stage 1 = 256 when
             the config is generated; the shipped stage-1 checkpoint was
             trained with the epoch count changed to 512)."""
    if sched_name == '256':
        return FULL_EPOCHS
    if stage == 1:
        return FULL_EPOCHS
    if sched_name == 'eopt':
        return load_schedule()[stage]
    raise AssertionError(f'unknown sched_name {sched_name}')


def resolve_epochs(epochs_arg, stage):
    """CLI helper: '--epochs eopt' or an integer string/int."""
    if isinstance(epochs_arg, str) and not epochs_arg.isdigit():
        return stage_epochs(stage, epochs_arg)
    return int(epochs_arg)


def sched_label(epochs_arg):
    """Metadata label: 'EOPT' for the schedule, '256' / '<n>ep' otherwise."""
    if isinstance(epochs_arg, str) and not epochs_arg.isdigit():
        return 'EOPT' if epochs_arg == 'eopt' else epochs_arg.upper()
    return '256' if int(epochs_arg) == FULL_EPOCHS else f'{epochs_arg}ep'

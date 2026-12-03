#!/usr/bin/env python3
"""Audit native dataset sequence completion, saved tensors and stage transfers."""
import argparse
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('audit output already exists')
    import torch
    from ldmr_unidet3d.dataset_protocol import DATASET_ORDER
    from ldmr_unidet3d.sequence import verify_hashes, sha256
    state = json.loads((args.run/'status.json').read_text())
    settings = json.loads((args.run/'arguments.json').read_text())
    if (state['status'] != 'complete' or state['completed_stages'] != list(range(1, 7))
            or not state['commands'] or any(c.get('returncode') != 0 for c in state['commands'])):
        raise ValueError('dataset sequence did not complete all six stages')
    verify_hashes(json.loads((args.run/'source_hashes.json').read_text()), 'dataset source')
    def finite(value):
        if isinstance(value, torch.Tensor):
            if not torch.isfinite(value).all():
                raise ValueError('nonfinite saved model/optimizer tensor')
        elif isinstance(value, dict):
            for item in value.values():
                finite(item)
        elif isinstance(value, (tuple, list)):
            for item in value:
                finite(item)
        elif isinstance(value, float) and not math.isfinite(value):
            raise ValueError('nonfinite optimizer scalar')
    stages = []
    previous = None
    protocol_id = None
    previous_bank = None
    for stage, dataset in enumerate(DATASET_ORDER, 1):
        verify_hashes(state['artifact_hashes'][str(stage)], 'dataset stage artifacts')
        directory = args.run/f'stage_{stage}_{dataset}'
        path = directory/f'epoch_{settings["epochs"]}.pth'
        checkpoint = torch.load(path, map_location='cpu')
        meta = checkpoint.get('meta', {})
        context = state['final_metrics'][str(stage)]['protocol']
        protocol_id = protocol_id or context['protocol_id']
        if (meta.get('dataset_incremental_protocol_id') != protocol_id
                or meta.get('dataset_incremental_stage') != stage
                or meta.get('epoch') != settings['epochs']
                or context['seen_datasets'] != list(DATASET_ORDER[:stage])):
            raise ValueError('dataset checkpoint/stage/context mismatch')
        if settings['method'] == 'tr3d_obj':
            if meta.get('dataset_incremental_method') != 'tr3d_obj':
                raise ValueError('checkpoint method differs from object run')
            if json.loads((directory / 'final_metrics.json').read_text())['protocol'] != context:
                raise ValueError('object stage metrics and sequence context disagree')
            if stage > 1:
                teacher = json.loads((args.run / f'stage_{stage}_pseudo.json').read_text())
                if (teacher.get('teacher_method') != 'tr3d_obj' or teacher['teacher_stage'] != stage - 1 or teacher['stage'] != stage
                        or teacher['teacher_sha256'] != sha256(previous)
                        or teacher['teacher_config_sha256'] != sha256(previous.parent / 'resolved_stage.py')):
                    raise ValueError('object stage teacher differs from preceding checkpoint/config')
            from ldmr_unidet3d.dataset_objects import load_bank
            descriptor = json.loads((directory / 'object_bank.json').read_text())
            bank = load_bank(descriptor, stage)
            if (context.get('method') != 'tr3d_obj' or context.get('memory_mode') != 'object'
                    or context.get('previous_object_bank') != previous_bank
                    or bank['previous_sha256'] != (previous_bank['sha256'] if previous_bank else None)
                    or bank['protocol_id'] != protocol_id):
                raise ValueError('object replay bank or training provenance differs from sequence')
            previous_bank = descriptor
        if not checkpoint.get('state_dict') or not checkpoint.get('optimizer'):
            raise ValueError('dataset checkpoint lacks weights or optimizer')
        finite(checkpoint['state_dict'])
        finite(checkpoint['optimizer'])
        if stage > 1:
            receipt = json.loads((directory/'loaded_initialization.json').read_text())
            if (receipt.get('loaded_state_exact') is not True or receipt['stage'] != stage
                    or receipt['protocol_id'] != protocol_id
                    or receipt['checkpoint_sha256'] != sha256(previous)
                    or receipt['matched_tensors'] != len(checkpoint['state_dict'])):
                raise ValueError('dataset actual-load receipt mismatch')
        stages.append(dict(stage=stage, dataset=dataset, checkpoint_sha256=sha256(path),
                           tensors=len(checkpoint['state_dict']), loaded_transfer_checked=stage > 1))
        previous = path
        del checkpoint
    report = dict(status='passed', protocol_id=protocol_id, method=settings['method'],
        diagnostic_scene_limit=settings.get('diagnostic_scene_limit'), stages=stages,
        scope='Six saved model/optimizer states, source/artifact integrity and five actual loaded transfers; accuracy is separate')
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2)
        stream.write('\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()

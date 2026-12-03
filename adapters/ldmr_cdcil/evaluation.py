"""Localized two-pass reference scoring; exact external GT parity is separate."""
import argparse
import json
import math
from pathlib import Path

from .configuration import activate, evaluation_config
from .contract import ORDER, PROTOCOL_ID, validate_checkpoint_metadata, validate_final_result
from .preflight import sha256
from .methods import method_id, validate_completed


def evaluate(roots, checkpoint, output, workers=2, method='fine_tuning'):
    import torch
    from incremental.eval_stage import run_eval, extract_pooled, _denan
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    checkpoint = Path(checkpoint).resolve()
    validate_completed(torch.load(checkpoint, map_location='cpu').get('meta', {}), 6, method)
    cfg = evaluation_config(6, roots, output/'runtime', checkpoint, workers)
    cfg.dump(str(output/'evaluation.py'))
    passes = run_eval(cfg, str(checkpoint), str(output/'runtime'), 2, stage=6)
    mean, raw = extract_pooled(passes)
    domains = {d:{f'mAP_{t}':sum(p[f'{d}/mAP_{t}'] for p in passes)/2
                  for t in ('0.25','0.50')} for d in ORDER}
    if any(not math.isfinite(v) or not 0 <= v <= 1 for row in domains.values() for v in row.values()):
        raise ValueError('missing or invalid per-dataset metrics')
    result = dict(per_dataset_mean=domains,
        dataset_arithmetic_average={f'mAP_{t}':sum(row[f'mAP_{t}'] for row in domains.values())/6
                                    for t in ('0.25','0.50')},protocol_id=PROTOCOL_ID, method=method, method_id=method_id(method), stage=6, passes=2,
        evaluation='unified_uniform_pooled', per_pass=raw, mean=mean,
        checkpoint=str(checkpoint), checkpoint_sha256=sha256(checkpoint),
        analysis_only=bool(getattr(run_eval, 'last_waiver', None)),
        reference_binary_gt_parity='not_verified')
    validate_final_result(result)
    (output/'result.json').write_text(json.dumps(_denan(result),indent=2,allow_nan=False)+'\n')
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--roots-json', required=True)
    p.add_argument('--upstream', required=True)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--receipt')
    p.add_argument('--method', choices=['fine_tuning','pseudo','ldmr','tr3d_obj'], default='fine_tuning')
    args = p.parse_args()
    activate(args.upstream)
    receipt_path = Path(args.receipt) if args.receipt else None
    receipt = None
    if receipt_path:
        from .sequence import verify_inputs
        receipt = json.loads(receipt_path.read_text())
        verify_inputs(receipt)
        if (receipt['status'] != 'training_complete_evaluation_pending'
                or receipt['stages'][-1]['sha256'] != sha256(args.checkpoint)
                or receipt.get('method', 'fine_tuning') != args.method):
            raise ValueError('evaluation checkpoint does not match completed training')
    try:
        result = evaluate(json.loads(Path(args.roots_json).read_text()), args.checkpoint, args.output, args.workers, args.method)
        if receipt is not None:
            receipt.update(status='local_evaluation_complete_gt_parity_pending',
                           evaluation_result=str(Path(args.output).resolve()/'result.json'))
    except Exception as exc:
        if receipt is not None:
            receipt.update(status='evaluation_failed', evaluation_error=repr(exc))
        raise
    finally:
        if receipt is not None:
            receipt_path.write_text(json.dumps(receipt, indent=2)+'\n')


if __name__ == '__main__':
    main()

"""Score TR3D neutral files using the actual pinned reference pooled scorer.

Run in the modern UniDet3D environment, independently of legacy inference.
Local GT results retain an explicit unresolved external-binary parity label.
"""
import argparse
import json
from pathlib import Path
from .configuration import activate
from .contract import ORDER,PROTOCOL_ID,validate_final_result
from .preflight import sha256
from ldmr_unidet3d.sequence import verify_hashes


def score(receipt_path,output):
    from protocol.score import score_one
    from incremental.eval_stage import _denan
    receipt_path=Path(receipt_path).resolve();receipt=json.loads(receipt_path.read_text())
    if (receipt.get('status')!='export_complete_scoring_pending' or receipt.get('detector')!='tr3d'
            or receipt.get('protocol_id')!=PROTOCOL_ID or receipt.get('stage')!=6
            or receipt.get('analysis_only') or len(receipt.get('passes',[]))!=2):
        raise ValueError('scoring requires a complete two-pass TR3D export')
    inputs={str(receipt_path):sha256(receipt_path),receipt['gt']:receipt['gt_sha256'],
            receipt['checkpoint']:receipt['checkpoint_sha256']}
    inputs.update({p['path']:p['sha256'] for p in receipt['passes']})
    verify_hashes(inputs,'neutral scorer input')
    per_pass=[score_one(receipt['gt'],p['path'],allow_missing=False) for p in receipt['passes']]
    keys=('pooled/mAP_0.25','pooled/mAP_0.50')
    mean={k:sum(p[k] for p in per_pass)/2 for k in keys}
    domains={d:{f'mAP_{t}':sum(p[f'{d}/mAP_{t}'] for p in per_pass)/2 for t in ('0.25','0.50')} for d in ORDER}
    average={f'mAP_{t}':sum(d[f'mAP_{t}'] for d in domains.values())/len(ORDER) for t in ('0.25','0.50')}
    result=dict(protocol_id=PROTOCOL_ID,detector='tr3d',method=receipt['method'],
        method_id=receipt['method_id'],stage=6,passes=2,evaluation='unified_uniform_pooled',
        analysis_only=False,per_pass=per_pass,mean=mean,per_dataset_mean=domains,
        dataset_arithmetic_average=average,checkpoint=receipt['checkpoint'],
        checkpoint_sha256=receipt['checkpoint_sha256'],
        reference_binary_gt_parity=receipt['reference_binary_gt_parity'],
        prediction_geometry=receipt['prediction_geometry'],inputs=inputs)
    validate_final_result(result);verify_hashes(inputs,'neutral scorer completed input')
    output=Path(output)
    with output.open('x') as stream:json.dump(_denan(result),stream,indent=2,allow_nan=False)
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--upstream',required=True)
    p.add_argument('--receipt',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();activate(a.upstream);score(a.receipt,a.output)


if __name__=='__main__':main()

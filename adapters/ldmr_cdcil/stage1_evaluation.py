"""Own-stage1 ScanNet report required beside fresh incremental results.

This is a separate 18-class/312-scene report, never a stage6 benchmark.
UniDet3D runs the reference evaluator. TR3D scores a stage1 neutral export.
"""
import argparse
import json
import math
from pathlib import Path
from .contract import PROTOCOL_ID
from .preflight import sha256


def summarize(passes):
    if len(passes) != 2: raise ValueError('stage1 requires two actual passes')
    kept = []
    for row in passes:
        counts = {'pooled/n_scenes':312, 'pooled/n_classes_total':18, 'pooled/n_classes_scored':18}
        if any(row.get(k) != v for k,v in counts.items()) or row.get('n_missing_scenes', 0):
            raise ValueError('stage1 requires all 312 ScanNet scenes and 18 classes')
        values = dict(counts)
        for threshold in ('0.25','0.50'):
            key = 'mAP_'+threshold
            for prefix in ('scannet/', 'pooled/'):
                value = row.get(prefix+key)
                if type(value) not in (float,int) or not math.isfinite(value) or not 0<=value<=1:
                    raise ValueError('invalid stage1 AP')
                values[prefix+key] = value
            if abs(values['scannet/'+key]-values['pooled/'+key])>1e-12:
                raise ValueError('stage1 pooled and ScanNet metrics must agree')
        kept.append(values)
    return kept, {key:sum(r['scannet/'+key] for r in kept)/2 for key in ('mAP_0.25','mAP_0.50')}


def write_report(passes, checkpoint, output, detector, method, inputs):
    from ldmr_unidet3d.sequence import verify_hashes
    kept, mean = summarize(passes)
    verify_hashes(inputs, 'stage1 evaluation completed inputs')
    report = dict(protocol_id=PROTOCOL_ID,stage=1,detector=detector,method=method,
        scope='own_stage1_scannet_18_classes',analysis_only=False,passes=2,
        per_pass=kept,scannet_mean=mean,checkpoint=str(checkpoint),
        checkpoint_sha256=inputs[str(checkpoint)],inputs=inputs,
        reference_binary_gt_parity='not_verified')
    with Path(output).open('x') as stream:json.dump(report,stream,indent=2,allow_nan=False)
    return report


def evaluate_unidet(roots,checkpoint,output,method,workers=2):
    import torch
    from incremental.eval_stage import run_eval
    from .configuration import evaluation_config
    from .methods import validate_completed
    checkpoint=Path(checkpoint).resolve()
    inputs={str(checkpoint):sha256(checkpoint)}
    validate_completed(torch.load(checkpoint,map_location='cpu').get('meta',{}),1,method)
    out=Path(output).resolve();out.mkdir(parents=True,exist_ok=False)
    cfg=evaluation_config(1,roots,out/'runtime',checkpoint,workers)
    config=out/'evaluation.py';cfg.dump(str(config));inputs[str(config)]=sha256(config)
    passes=run_eval(cfg,str(checkpoint),str(out/'runtime'),2,stage=1)
    if getattr(run_eval,'last_waiver',None):raise ValueError('analysis-only stage1 evaluation rejected')
    return write_report(passes,checkpoint,out/'result.json','unidet3d',method,inputs)


def score_tr3d(receipt_path,output):
    from protocol.score import score_one
    from ldmr_unidet3d.sequence import verify_hashes
    receipt_path=Path(receipt_path).resolve();r=json.loads(receipt_path.read_text())
    if (r.get('status')!='export_complete_scoring_pending' or r.get('stage')!=1
            or r.get('detector')!='tr3d' or r.get('protocol_id')!=PROTOCOL_ID
            or r.get('analysis_only') or r.get('validation_scenes')!=312 or len(r.get('passes',[]))!=2):
        raise ValueError('complete production stage1 export required')
    inputs={str(receipt_path):sha256(receipt_path),r['checkpoint']:r['checkpoint_sha256'],r['gt']:r['gt_sha256']}
    inputs.update({p['path']:p['sha256'] for p in r['passes']})
    verify_hashes(inputs,'stage1 scoring inputs')
    passes=[score_one(r['gt'],p['path'],allow_missing=False) for p in r['passes']]
    return write_report(passes,r['checkpoint'],output,'tr3d',r['method'],inputs)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--detector',choices=['unidet3d','tr3d'],required=True)
    p.add_argument('--upstream',required=True);p.add_argument('--output',required=True)
    p.add_argument('--checkpoint');p.add_argument('--roots');p.add_argument('--receipt')
    p.add_argument('--method',choices=['fine_tuning','pseudo','ldmr','tr3d_obj'],default='ldmr')
    a=p.parse_args()
    from .configuration import activate
    activate(a.upstream)
    if a.detector=='tr3d':
        if not a.receipt:p.error('--receipt required for TR3D')
        score_tr3d(a.receipt,a.output)
    else:
        if not a.roots or not a.checkpoint:p.error('--roots and --checkpoint required for UniDet3D')
        evaluate_unidet(json.loads(Path(a.roots).read_text()),a.checkpoint,a.output,a.method)


if __name__=='__main__':main()

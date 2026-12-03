"""Two-pass uniform UniDet3D joint scoring, separate from its training recipe."""
import argparse,json,math
from pathlib import Path
import torch
from .configuration import activate,evaluation_config
from .joint_contract import identity,validate_completed
from .contract import ORDER,PROTOCOL_ID,validate_final_result
from .preflight import sha256


def evaluate(roots,checkpoint,output,workers=2):
    from incremental.eval_stage import run_eval,extract_pooled,_denan
    validate_completed(torch.load(checkpoint,map_location='cpu')['meta'],'unidet3d')
    out=Path(output).resolve();out.mkdir(parents=True,exist_ok=False)
    cfg=evaluation_config(6,roots,out/'runtime',checkpoint,workers);cfg.dump(str(out/'evaluation.py'))
    passes=run_eval(cfg,str(checkpoint),str(out/'runtime'),2,stage=6);mean,raw=extract_pooled(passes)
    domains={d:{f'mAP_{t}':sum(p[f'{d}/mAP_{t}'] for p in passes)/2 for t in ('0.25','0.50')} for d in ORDER}
    if any(not math.isfinite(v) or not 0<=v<=1 for values in domains.values() for v in values.values()):raise ValueError('invalid joint native metrics')
    result=dict(protocol_id=PROTOCOL_ID,joint_protocol_id=identity('unidet3d'),detector='unidet3d',method='joint',
        method_id=identity('unidet3d'),stage=6,passes=2,evaluation='unified_uniform_pooled',
        analysis_only=bool(getattr(run_eval,'last_waiver',None)),per_pass=raw,mean=mean,per_dataset_mean=domains,
        dataset_arithmetic_average={f'mAP_{t}':sum(v[f'mAP_{t}'] for v in domains.values())/6 for t in ('0.25','0.50')},
        checkpoint=str(checkpoint),checkpoint_sha256=sha256(checkpoint),reference_binary_gt_parity='not_verified')
    validate_final_result(result);(out/'result.json').write_text(json.dumps(_denan(result),indent=2,allow_nan=False)+'\n');return result


def main():
    p=argparse.ArgumentParser()
    for key in ('roots','upstream','checkpoint','output'):p.add_argument('--'+key,required=True)
    a=p.parse_args();activate(a.upstream);evaluate(json.loads(Path(a.roots).read_text()),a.checkpoint,a.output)


if __name__=='__main__':main()

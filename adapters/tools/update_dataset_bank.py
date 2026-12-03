#!/usr/bin/env python3
"""Persist an original LDMR dataset scene-bank transition in the legacy runtime."""
import argparse
import json
from pathlib import Path
import pickle
import sys
REPO=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(REPO),str(REPO/'adapters'),str(REPO/'configs/_base_/class_mappings')]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('exports-json','collection','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--collection-sha256',required=True)
    parser.add_argument('--expected-steps',type=int,nargs='+',required=True)
    parser.add_argument('--stage',type=int,required=True)
    parser.add_argument('--budget',type=int,default=120)
    parser.add_argument('--seed',type=int,default=200)
    parser.add_argument('--previous',type=Path)
    parser.add_argument('--previous-sha256')
    parser.add_argument('--diagnostic',action='store_true')
    parser.add_argument('--context-recovery',type=Path)
    parser.add_argument('--context-recovery-sha256')
    args=parser.parse_args()
    from ldmr_unidet3d.dataset_protocol import DatasetIncrementalProtocol,DATASET_ORDER
    from ldmr_unidet3d.sequence import verify_hashes,sha256
    from ldmr_tr3d.dataset_bank_state import advance_dataset_bank
    exports=json.loads(args.exports_json.read_text())
    payloads={d:pickle.loads(Path(exports[d]['train']).read_bytes()) for d in DATASET_ORDER}
    protocol=DatasetIncrementalProtocol(payloads['scannet']['dataset_classes'])
    counts={}
    for stage,domain in enumerate(DATASET_ORDER,1):
        payload=payloads[domain]
        if (payload['protocol_id']!=protocol.identity or payload['dataset']!=domain
                or payload['split']!='train' or tuple(payload['global_classes'])!=protocol.global_classes
                or {d:tuple(v) for d,v in payload['dataset_classes'].items()}!=protocol.classes):
            raise ValueError('dataset bank requires matching official native training exports')
        verify_hashes(payload['annotations_sha256'],'dataset bank native annotation sources')
        counts[stage]=len(payload['records'])
    records=payloads[protocol.current_dataset(args.stage)]['records']
    # Diagnostic collection may explicitly limit the incoming candidate set.
    if args.diagnostic:
        context=json.loads((args.collection/'context.json').read_text())
        wanted={s['scene_id'] for s in context['seats'] if s['save_stage']==args.stage}
        records=[r for r in records if r['sample_idx'] in wanted]
    receipt=advance_dataset_bank(records,protocol,args.stage,args.collection,args.output,
        expected_steps=args.expected_steps,collection_sha256=args.collection_sha256,
        scene_counts=counts,budget=args.budget,seed=args.seed,previous=args.previous,
        previous_sha256=args.previous_sha256,diagnostic=args.diagnostic,
        context_recovery=args.context_recovery,context_recovery_sha256=args.context_recovery_sha256)
    print(json.dumps(dict(status=receipt['status'],stage=args.stage,
        complete_sha256=sha256(args.output/'complete.json')),indent=2))


if __name__=='__main__':
    main()

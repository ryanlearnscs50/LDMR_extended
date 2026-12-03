#!/usr/bin/env python3
"""Publish an aligned LDMR bank with the original selector in the legacy runtime."""
import argparse,json,sys
from pathlib import Path
REPO=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(REPO),str(REPO/'adapters'),str(REPO/'configs/_base_/class_mappings')]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('exports','collection','collection-sha256','output'):p.add_argument('--'+name,required=True)
    p.add_argument('--stage',type=int,required=True)
    p.add_argument('--budget',type=int,default=120);p.add_argument('--seed',type=int,default=0)
    p.add_argument('--previous');p.add_argument('--previous-sha256')
    p.add_argument('--diagnostic',action='store_true');p.add_argument('--expected-steps',type=int,nargs='+')
    p.add_argument('--detector',choices=['unidet3d','tr3d'],default='unidet3d')
    a=p.parse_args()
    from ldmr_cdcil.bank import publish
    print(json.dumps(publish(a.stage,a.exports,a.collection,a.collection_sha256,a.output,
        budget=a.budget,seed=a.seed,previous=a.previous,previous_sha256=a.previous_sha256,
        diagnostic=a.diagnostic,expected_steps=a.expected_steps,detector=a.detector),indent=2))

if __name__=='__main__':main()

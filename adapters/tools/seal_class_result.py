#!/usr/bin/env python3
"""Publish one full ScanNet35 class result after independent saved-state/metric audits."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from ldmr_unidet3d.class_results import seal_result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('--checkpoint-audit',type=Path,required=True)
    parser.add_argument('--metric-audit',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('class result exists; refusing to overwrite evidence')
    result = seal_result(args.run,args.checkpoint_audit,args.metric_audit)
    with args.output.open('x') as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
        stream.write('\n')
    print(json.dumps(result['final_metrics']))


if __name__ == '__main__':
    main()

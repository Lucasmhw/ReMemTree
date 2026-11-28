"""Fetch pinned official Chronos-2 source and public 478MB safetensors weights."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from rememtree.foundation import fetch_foundation, SOURCE_ROOT, MODEL_ROOT

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root',default=str(SOURCE_ROOT))
    parser.add_argument('--model-root',default=str(MODEL_ROOT))
    args=parser.parse_args()
    result=fetch_foundation(args.source_root,args.model_root)
    print(json.dumps({'source_commit':result['source']['commit'],'model_revision':result['model']['revision'],
                      'weights_sha256':result['model']['weights_sha256'],'weights_bytes':result['model']['weights_bytes']},indent=2))

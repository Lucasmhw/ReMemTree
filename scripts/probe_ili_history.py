"""Predeclared ILI history-length diagnostic; train/validation only.

The original 16-step diagnostic remains intact. Longer histories are sensible
for weekly epidemiological series, but are selected only on validation.
"""
import argparse
from pathlib import Path
from rememtree.utils import save_json,sha256
import probe_context_reference as reference

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--data-root',required=True);parser.add_argument('--output',required=True)
    args=parser.parse_args();root=Path(args.output);root.mkdir(parents=True,exist_ok=True)
    if any(root.iterdir()):raise FileExistsError('Fresh output required')
    save_json(root/'length_plan.json',{'dataset':'illness','lookbacks':[32,64,128],
        'selection':'Combine with original L16; choose two best scores with distinct context mode or lookback; tie by lookback then candidate index',
        'source_sha256':sha256(__file__),'test_predictions':False})
    for length in [32,64,128]:
        reference.LOOKBACK['illness']=length
        reference.run('illness',args.data_root,root/f'L{length}')

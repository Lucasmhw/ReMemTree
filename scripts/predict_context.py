"""Portable CPU prediction from a saved context checkpoint and local CSV data."""
import argparse,json
from pathlib import Path
import numpy as np
from rememtree.context import ContextConfig,make_context_frame,scores
from rememtree.train_context import checkpoint_load_context,predict_context
from rememtree.data import load_dataset,Scaler
from rememtree.train import require_observed_heldout
from rememtree.utils import save_json,sha256

def predict(checkpoint,data_root,split,output):
    output=Path(output)
    if output.exists() and any(output.iterdir()):raise FileExistsError('Use a fresh prediction directory')
    if split not in {'val','test'}:raise ValueError('Choose val or test')
    model,payload=checkpoint_load_context(checkpoint);cfg=payload['training_config'];saved=payload['data_manifest']
    segments,scaler,info=load_dataset(cfg['dataset'],data_root,cfg['lookback'],cfg['horizon'],cfg['clip'],
        split=cfg['split'],scaler=Scaler.from_dict(saved['scaler']))
    for key in ['sha256','columns','boundaries','lookback','horizon','scaler']:
        if info[key]!=saved[key]:raise ValueError('Data mismatch: '+key)
    require_observed_heldout(segments[split]);frame=make_context_frame(segments[split],scaler,ContextConfig(**payload['context_config']))
    prediction=predict_context(model,frame);output.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(output/'predictions.npz',prediction=prediction,truth=frame.truth,
        raw_prediction=prediction*scaler.std+scaler.mean,raw_truth=frame.truth*scaler.std+scaler.mean,
        target_dates=segments[split].dates[cfg['horizon']:].astype(str),origin_index=np.arange(len(prediction)))
    save_json(output/'metrics.json',{'metrics':scores(prediction,frame.truth),'split':split,
        'checkpoint_sha256':sha256(checkpoint),'predictions_sha256':sha256(output/'predictions.npz'),
        'source_config':cfg,'data_manifest':info,'scale':'train-standardized, unclipped ground truth'})

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--checkpoint',required=True);parser.add_argument('--data-root',required=True)
    parser.add_argument('--split',choices=['val','test'],default='test');parser.add_argument('--output',required=True)
    a=parser.parse_args();predict(a.checkpoint,a.data_root,a.split,a.output)

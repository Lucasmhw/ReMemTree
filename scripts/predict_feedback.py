"""Reload an innovation or signed-gate checkpoint for causal sequential forecasting."""
import argparse
from pathlib import Path
import numpy as np
import torch
from rememtree.context import scores
from rememtree.utils import save_json, sha256, seed_everything
from audit_exchange_innovation import data


def run(checkpoint,data_root,split,output,variant):
    output=Path(output)
    if output.exists(): raise FileExistsError('Prior predictions preserved')
    seed_everything(17,True,1); metadata=torch.load(checkpoint,map_location='cpu',weights_only=True)
    if metadata['format_version']==4:
        from rememtree.innovation import load,forecast
        def predict(m,p,f,o,v): return forecast(m,p,f,o,v),None
    elif metadata['format_version']==6:
        from rememtree.feedback_gate import load,forecast as predict
    else: raise ValueError('Expected a feedback-format checkpoint')
    model,payload=load(checkpoint); frames,observed,segments=data(payload,data_root,(split,))
    prediction,trace=predict(model,payload,frames[split],observed[split],variant)
    fresh,p=load(checkpoint); again,_=predict(fresh,p,frames[split],observed[split],variant)
    np.testing.assert_array_equal(prediction,again); output.mkdir(parents=True)
    np.savez_compressed(output/'predictions.npz',prediction=prediction,truth=frames[split].truth,label_mask=frames[split].label_mask,
        origin_dates=segments[split].dates[:-4].astype(str),target_dates=segments[split].dates[4:].astype(str),**(trace or {}))
    result=dict(metrics=scores(prediction,frames[split].truth),checkpoint_sha256=sha256(checkpoint),predictions_sha256=sha256(output/'predictions.npz'),reload_max_abs_difference=0.,variant=variant)
    save_json(output/'metrics.json',result); print(result)


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--checkpoint',required=True); p.add_argument('--data-root',required=True)
    p.add_argument('--split',default='test',choices=('val','test')); p.add_argument('--output',required=True); p.add_argument('--variant',default='full')
    a=p.parse_args(); run(a.checkpoint,a.data_root,a.split,a.output,a.variant)

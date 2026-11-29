"""Finite train/validation-only reference diagnostic; no test predictions."""
import argparse,itertools,json,time
from pathlib import Path
import numpy as np
from rememtree.data import load_dataset
from rememtree.context import ContextConfig,make_context_frame,fit_context_reference,reference_predict,scores
from rememtree.utils import save_json,sha256

LOOKBACK={'etth1':64,'exchange_rate':32,'illness':16,'weather_clean':32}
def run(dataset, data_root, output):
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    if any(output.iterdir()): raise FileExistsError('Use a fresh diagnostic directory')
    combinations=list(itertools.product(['identity','last','mean','revin'],
                     [('full','mse'),('diagonal','mse'),('diagonal','huber')],[.1,10.,1000.]))
    plan={'dataset':dataset,'lookback':LOOKBACK[dataset],'horizon':4,'input_clip':1000.,
          'candidates':[{'mode':m,'coupling':c,'loss':l,'ridge':r} for m,(c,l),r in combinations],
          'split':'ratio','test_predictions':False,'selection':'smallest max(val MSE/persistence MSE,val MAE/persistence MAE), then index',
          'source_sha256':{str(p):sha256(p) for p in [Path(__file__),Path(__file__).resolve().parents[1]/'src/rememtree/context.py']}}
    save_json(output/'plan.json',plan)
    segments,scaler,info=load_dataset(dataset,data_root,LOOKBACK[dataset],4,1000.)
    save_json(output/'data_manifest.json',info)
    val=segments['val']; truth=(val.raw[4:]-scaler.mean)/scaler.std
    persistence=(val.raw[:-4]-scaler.mean)/scaler.std
    normalizers=scores(persistence,truth)
    rows=[]; cache={}
    for i,item in enumerate(plan['candidates']):
        start=time.perf_counter(); cfg=ContextConfig(mode=item['mode'])
        if cfg.mode not in cache:
            cache[cfg.mode]=(make_context_frame(segments['train'],scaler,cfg),make_context_frame(val,scaler,cfg))
        train,validation=cache[cfg.mode]
        weight=fit_context_reference(train,item['ridge'],item['coupling'],item['loss'])
        prediction=reference_predict(validation,weight,cfg)
        row={'candidate':i,**item,**scores(prediction,truth),'seconds':time.perf_counter()-start}
        row['score']=max(row['mse']/normalizers['mse'],row['mae']/normalizers['mae'])
        np.savez_compressed(output/f'candidate_{i:02d}.npz',weight=weight,validation_prediction=prediction,validation_truth=truth)
        row['artifact_sha256']=sha256(output/f'candidate_{i:02d}.npz'); rows.append(row)
        save_json(output/'progress.json',{'complete_candidates':len(rows),'rows':rows})
        print(json.dumps(row),flush=True)
    selected=min(rows,key=lambda r:(r['score'],r['candidate']))
    report={'dataset':dataset,'normalizers':normalizers,'candidates':rows,'selected':selected,
            'test_predictions':False,'plan_sha256':sha256(output/'plan.json')}
    save_json(output/'complete.json',report); return report

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--dataset',choices=LOOKBACK,required=True)
    parser.add_argument('--data-root',required=True); parser.add_argument('--output',required=True)
    a=parser.parse_args(); run(a.dataset,a.data_root,a.output)

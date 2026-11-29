"""Fresh checkpoint inference for the physical Solar refinement (format five)."""
import argparse
from pathlib import Path
import numpy as np
from rememtree.context import scores
from rememtree.solar_refinement import load, forecast
from rememtree.utils import seed_everything, save_json, sha256
from evaluate_solar_refinement import frame_for, VARIANTS


def run(checkpoint,data_root,split,output,variant):
    output=Path(output)
    if output.exists(): raise FileExistsError('Existing predictions preserved')
    seed_everything(17,True,1)
    model,payload=load(checkpoint,double=True); frame,scaler,segment=frame_for(payload,data_root,split)
    name='full' if variant=='unprojected_full' else variant; projected=False if variant=='unprojected_full' else None
    predicted=forecast(model,payload,frame,scaler,name,projected)
    fresh,p=load(checkpoint,double=True); again=forecast(fresh,p,frame,scaler,name,projected)
    np.testing.assert_array_equal(predicted,again); output.mkdir(parents=True)
    np.savez_compressed(output/'predictions.npz',prediction=predicted,truth=frame.truth,label_mask=frame.label_mask,
        origin_dates=segment.dates[:-4].astype(str),target_dates=segment.dates[4:].astype(str))
    result=dict(metrics=scores(predicted,frame.truth),checkpoint_sha256=sha256(checkpoint),predictions_sha256=sha256(output/'predictions.npz'),reload_max_abs_difference=0.,variant=variant)
    save_json(output/'metrics.json',result); print(result)


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--checkpoint',required=True); p.add_argument('--data-root',required=True)
    p.add_argument('--split',default='test',choices=('val','test')); p.add_argument('--output',required=True); p.add_argument('--variant',default='full',choices=VARIANTS)
    a=p.parse_args(); run(a.checkpoint,a.data_root,a.split,a.output,a.variant)

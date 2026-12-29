"""Reload four selected checkpoints locally and compare their completed test predictions."""
import argparse,json
from pathlib import Path
import numpy as np
from rememtree.utils import save_json,sha256,environment,seed_everything
from predict_context import predict

def check(root,data_root,output):
    root=Path(root);output=Path(output)
    if output.exists():raise FileExistsError('Keep existing portability evidence')
    seed_everything(17,True,1);rows=[]
    for ds in ['illness','weather_clean','etth1','exchange_rate']:
        folder=root/ds;predict(folder/'checkpoint.pt',data_root,'test',folder/'local_prediction')
        with np.load(folder/'server_test.npz') as server,np.load(folder/'local_prediction/predictions.npz') as local:
            np.testing.assert_allclose(local['truth'],server['truth'],rtol=1e-12,atol=1e-14)
            np.testing.assert_allclose(local['prediction'],server['prediction'],rtol=1e-6,atol=1e-7)
            if not np.array_equal(local['target_dates'],server['target_dates']):raise ValueError('Target dates differ')
            rows.append({'dataset':ds,'predictions':len(local['prediction']),
                'max_abs_prediction_difference':float(np.max(np.abs(local['prediction']-server['prediction']))),
                'checkpoint_sha256':sha256(folder/'checkpoint.pt'),
                'server_test_sha256':sha256(folder/'server_test.npz'),
                'local_predictions_sha256':sha256(folder/'local_prediction/predictions.npz')})
    receipt={'passed':True,'scope':'Windows CPU fresh test reload vs completed server test; first predeclared seed',
        'prediction_tolerance':{'rtol':1e-6,'atol':1e-7},'checks':rows,'environment':environment(),
        'source_sha256':sha256(__file__)}
    save_json(output,receipt);print(json.dumps(receipt,indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',required=True);parser.add_argument('--data-root',required=True);parser.add_argument('--output',required=True)
    a=parser.parse_args();check(a.root,a.data_root,a.output)

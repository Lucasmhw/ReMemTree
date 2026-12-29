"""Recompute every validation feedback stream and fixed-provider identity."""
from pathlib import Path
import numpy as np
import torch
from rememtree.feedback_gate import gate, load, forecast
from rememtree.spectrum import predict_spectrum
from rememtree.train_spectrum import load_spectrum
from rememtree.context import scores
from rememtree.utils import sha256, seed_everything
from audit_exchange_innovation import data
from audit_exchange_readout import local_path
from run_exchange_feedback_gate import aggregate, SEEDS
from run_solar_study import read


def audit(project, root, data_root):
    project,root=Path(project),Path(root); seed_everything(17,True,1)
    plan,complete=read(root/'plan.json'),read(root/'complete.json')
    if complete['plan_sha256']!=sha256(root/'plan.json') or complete['test_predictions']: raise ValueError('Completion identity differs')
    if len(plan['candidates'])!=148 or plan['seeds']!=list(SEEDS): raise ValueError('Grid/seed coverage differs')
    for name,expected in plan['source_sha256'].items():
        if sha256(project/name)!=expected: raise ValueError('Frozen source changed: '+name)
    all_rows=[]; maximum=0.; references=[]
    for parent in plan['parents']:
        cache={}; ref=None; normalizers=None; providers=[]
        for provider,row in enumerate(parent['providers']):
            path=local_path(project,row['checkpoint']); providers.append(path)
            if sha256(path)!=row['checkpoint_sha256']: raise ValueError('Fixed provider changed')
            model,payload=load_spectrum(path,double=True); frames,observed,_=data(payload,data_root,('train','val'))
            current=predict_spectrum(model,frames['val'],'reference')
            if ref is not None: np.testing.assert_array_equal(ref,current)
            ref=current; cache[provider]=predict_spectrum(model,frames['val'],'full')-ref
            if normalizers is None: normalizers=scores(predict_spectrum(model,frames['train'],'reference'),frames['train'].truth)
        references.append(ref); summary=read(root/f"seed_{parent['seed']}_summary.json")
        np.testing.assert_allclose(list(normalizers.values()),list(summary['gate_normalizers'].values()),rtol=1e-12)
        saved=summary['rows']
        if [r['candidate'] for r in saved]!=list(range(148)): raise ValueError('Incomplete validation streams')
        middle=len(ref)//2; intervals=((0,middle),(middle,len(ref))); truth=frames['val'].truth
        for candidate,spec in enumerate(plan['candidates']):
            row=saved[candidate]; path=root/'fits'/f"seed_{parent['seed']}"/f'candidate_{candidate:03d}.npz'
            if sha256(path)!=row['artifact_sha256']: raise ValueError('Stream artifact changed')
            with np.load(path) as a:
                predicted=a['prediction'].copy(); np.testing.assert_array_equal(a['truth'],truth)
                if spec['kind']=='reference': actual=ref.copy()
                elif spec['kind']=='static': actual=ref+cache[spec['provider']]
                else:
                    actual,trace=gate(ref,cache[spec['provider']],observed['val'],4,spec,summary['gate_normalizers'])
                    np.testing.assert_allclose(trace['multiplier'],a['multiplier'],rtol=1e-8,atol=1e-10)
                    np.testing.assert_allclose(trace['weights'],a['weights'],rtol=1e-8,atol=1e-10)
                    if np.max(np.abs(a['multiplier']))>1.: raise ValueError('Gate expanded correction')
                    np.testing.assert_array_equal(a['multiplier'][:4],0.)
                np.testing.assert_array_equal(a['feedback_origin'],np.arange(len(ref))-4)
            np.testing.assert_allclose(actual,predicted,rtol=1e-10,atol=1e-12)
            maximum=max(maximum,float(np.max(np.abs(actual-predicted))))
            if row['metrics']!=scores(predicted,truth) or row['blocks']!=[scores(predicted[a:b],truth[a:b]) for a,b in intervals]:
                raise ValueError('Validation arithmetic differs')
            all_rows.append(row)
        selected=next(r for r in complete['selected'] if r['seed']==parent['seed']); path=local_path(project,selected['checkpoint'])
        if sha256(path)!=selected['checkpoint_sha256']: raise ValueError('Selected gate changed')
        model,p=load(path); provider=complete['winner']['config']['provider']
        original=torch.load(providers[provider],map_location='cpu',weights_only=True)
        for name,value in original['state_dict'].items():
            if not torch.equal(value,p['parent_model']['state_dict'][name]): raise ValueError('Gate changed frozen neural weights')
        if any(p['parent_model'][k]!=original[k] for k in ('training_config','context_config','model_config','data_manifest')):
            raise ValueError('Provider metadata changed')
        if p['validation_selection']!=complete['winner'] or p['gate_config']!=complete['winner']['config']: raise ValueError('Checkpoint selection differs')
        actual,_=forecast(model,p,frames['val'],observed['val'])
        with np.load(root/'fits'/f"seed_{parent['seed']}"/f"candidate_{complete['winner']['candidate']:03d}.npz") as a:
            np.testing.assert_allclose(actual,a['prediction'],rtol=1e-10,atol=1e-12)
            if scores(a['prediction'],a['truth'])!=p['validation'] or selected['validation']!=p['validation']: raise ValueError('Selected validation metadata differs')
    for ref in references[1:]: np.testing.assert_array_equal(ref,references[0])
    rows,winner=aggregate(plan,all_rows); saved=read(root/'candidate_rows.json')
    if rows!=saved['rows'] or winner!=saved['selected'] or winner!=complete['winner']: raise ValueError('Validation selection differs')
    return dict(passed=True,candidates=148,seed_candidate_artifacts=len(all_rows),winner=winner,
        validation_prediction_max_abs_difference=maximum,fixed_parent_weights_unchanged=True,
        training_plan_sha256=sha256(root/'plan.json'),test_predictions=False)

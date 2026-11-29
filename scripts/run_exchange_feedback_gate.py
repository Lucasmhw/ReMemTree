"""Select causal signed-feedback gates using validation streams only."""
import argparse
import copy
import itertools
from pathlib import Path
import numpy as np
import torch
from rememtree.feedback_gate import gate, load, forecast
from rememtree.spectrum import predict_spectrum
from rememtree.train_spectrum import load_spectrum
from rememtree.context import scores
from rememtree.train_fidelity import SOURCE
from rememtree.utils import sha256, seed_everything, environment
from audit_exchange_innovation import data
from run_solar_study import read, immutable

PROJECT = Path(__file__).resolve().parents[1]
SEEDS = (20261130, 20261201, 20261202)


def plan(root):
    root = Path(root).resolve()
    if root.exists(): raise FileExistsError(root)
    original = read(PROJECT/'results/phase11/study/plan.json')['parents']; parents = []
    for row in original:
        providers = [dict(checkpoint=row['checkpoint'], checkpoint_sha256=row['checkpoint_sha256'])]
        for phase in (11, 12):
            path = PROJECT/f'results/phase{phase}/evaluation/sealed'/f"seed_{row['seed']}"/'checkpoint.pt'
            providers.append(dict(checkpoint=str(path), checkpoint_sha256=sha256(path)))
        parents.append(dict(seed=row['seed'], providers=providers))
    candidates = [dict(kind='reference', provider=0)]
    candidates += [dict(kind='static', provider=i) for i in range(3)]
    candidates += [dict(kind='gate', provider=i, half_life=half, learning_rate=rate, mse_weight=alpha, scope=scope)
        for i, half, rate, alpha, scope in itertools.product(range(3), (16., 64., 256., None), (.1, 1., 10.), (.5, 1.), ('global', 'channel'))]
    code = (*SOURCE, 'src/rememtree/train_spectrum.py', 'src/rememtree/feedback_gate.py', 'scripts/run_exchange_feedback_gate.py',
            'scripts/audit_exchange_innovation.py', 'docs/EXCHANGE_FEEDBACK_GATE_PROTOCOL.md')
    if len(candidates)!=148 or [p['seed'] for p in parents]!=list(SEEDS): raise ValueError('Grid differs')
    immutable(root/'plan.json', dict(study='signed_delayed_feedback_gate_v1', parents=parents, candidates=candidates,
        source_sha256={p: sha256(PROJECT/p) for p in code}, seeds=list(SEEDS), expected_candidates=148, test_predictions=False,
        selection='Gate-family configurations must lower both global and both-half validation means. Minimize worse-half minimax; tie by candidate ID. Zero fallback at score one. Static controls diagnostic only.',
        scope='Previously observed historical test; no untouched confirmation claim'))
    print(dict(candidates=148, plan_sha256=sha256(root/'plan.json')), flush=True)


def verify(root):
    plan = read(Path(root)/'plan.json')
    for name, expected in plan['source_sha256'].items():
        if sha256(PROJECT/name)!=expected: raise ValueError('Frozen source changed: '+name)
    for p in plan['parents']:
        for row in p['providers']:
            if sha256(row['checkpoint'])!=row['checkpoint_sha256']: raise ValueError('Provider changed')
    return plan


def aggregate(plan, rows):
    result = []
    for candidate, spec in enumerate(plan['candidates']):
        group = [r for r in rows if r['candidate']==candidate]
        if len(group)!=3: raise ValueError('All three seeds required')
        mean = {k: float(np.mean([r['metrics'][k] for r in group])) for k in ('mse', 'mae')}
        reference = group[0]['reference_metrics']
        block_mean = [{k: float(np.mean([r['blocks'][i][k] for r in group])) for k in mean} for i in range(2)]
        ratios = [float(max(block_mean[i][k]/group[0]['reference_blocks'][i][k] for k in mean)) for i in range(2)]
        eligible = (all(mean[k]<reference[k]-1e-12 for k in mean) and
            all(block_mean[i][k]<group[0]['reference_blocks'][i][k]-1e-12 for i in range(2) for k in mean) and spec['kind']=='gate')
        result.append(dict(candidate=candidate, config=spec, mean_validation=mean, reference_validation=reference,
            validation_half_ratios=ratios, score=1. if candidate==0 else max(ratios), eligible=eligible or candidate==0))
    winner = min((r for r in result if r['eligible']), key=lambda r: (r['score'], r['candidate']))
    return result, winner


def run(root):
    root=Path(root).resolve(); plan=verify(root); seed_everything(17, True, 1); all_rows=[]; norms={}
    if (root/'candidate_rows.json').exists(): raise FileExistsError('Prior choices preserved')
    for parent in plan['parents']:
        cache = {}; seed=parent['seed']; normalizers=None; ref=None
        for provider, row in enumerate(parent['providers']):
            model,payload=load_spectrum(row['checkpoint'],double=True)
            frames,observed,_=data(payload,payload['training_config']['data_root'],('train','val'))
            current_ref=predict_spectrum(model,frames['val'],'reference')
            if ref is not None: np.testing.assert_array_equal(current_ref,ref)
            ref=current_ref; full=predict_spectrum(model,frames['val'],'full'); cache[provider]=full-ref
            if normalizers is None:
                normalizers=scores(predict_spectrum(model,frames['train'],'reference'),frames['train'].truth)
                if any(v<=0 for v in normalizers.values()): raise ValueError('Degenerate training reference')
        norms[seed]=normalizers; truth=frames['val'].truth; middle=len(ref)//2; intervals=((0,middle),(middle,len(ref)))
        seed_rows=[]
        for candidate,spec in enumerate(plan['candidates']):
            if spec['kind']=='reference': predicted=ref.copy(); trace=dict(multiplier=np.zeros_like(ref),weights=np.empty(0),feedback_origin=np.arange(len(ref))-4)
            elif spec['kind']=='static': predicted=ref+cache[spec['provider']]; trace=dict(multiplier=np.ones_like(ref),weights=np.empty(0),feedback_origin=np.arange(len(ref))-4)
            else: predicted,trace=gate(ref,cache[spec['provider']],observed['val'],4,spec,normalizers)
            path=root/'fits'/f'seed_{seed}'/f'candidate_{candidate:03d}.npz'; path.parent.mkdir(parents=True,exist_ok=True)
            if path.exists(): raise FileExistsError(path)
            np.savez_compressed(path,prediction=predicted,truth=truth,**trace)
            seed_rows.append(dict(seed=seed,candidate=candidate,metrics=scores(predicted,truth),
                blocks=[scores(predicted[a:b],truth[a:b]) for a,b in intervals],reference_metrics=scores(ref,truth),
                reference_blocks=[scores(ref[a:b],truth[a:b]) for a,b in intervals],artifact_sha256=sha256(path)))
        immutable(root/f'seed_{seed}_summary.json',dict(rows=seed_rows,gate_normalizers=normalizers,environment=environment()))
        all_rows.extend(seed_rows); print(dict(seed=seed,validation_streams=len(seed_rows)),flush=True)
    rows,winner=aggregate(plan,all_rows); immutable(root/'candidate_rows.json',dict(rows=rows,selected=winner,test_predictions=False))
    selected=[]
    for parent in plan['parents']:
        seed=parent['seed']; provider=parent['providers'][winner['config']['provider']]
        raw=copy.deepcopy(torch.load(provider['checkpoint'],map_location='cpu',weights_only=True)); raw.pop('optimizer_state_dict',None)
        with np.load(root/'fits'/f'seed_{seed}'/f"candidate_{winner['candidate']:03d}.npz") as a: wanted=a['prediction'].copy(); truth=a['truth'].copy()
        payload=dict(format_version=6,model_type='rememtree_spectrum_signed_feedback_gate',parent_model=raw,
            gate_config=winner['config'],gate_normalizers=norms[seed],seed=seed,validation=scores(wanted,truth),
            validation_selection=winner,parent_checkpoint_sha256=provider['checkpoint_sha256'],source_sha256=plan['source_sha256'],environment=environment())
        path=root/'selected'/f'seed_{seed}'/'checkpoint.pt'; path.parent.mkdir(parents=True); torch.save(payload,path)
        model,p=load(path); frames,observed,_=data(p,raw['training_config']['data_root'],('val',))
        actual,_=forecast(model,p,frames['val'],observed['val']); fresh,q=load(path); again,_=forecast(fresh,q,frames['val'],observed['val'])
        np.testing.assert_array_equal(actual,again); np.testing.assert_allclose(actual,wanted,rtol=1e-12,atol=1e-14)
        immutable(path.parent/'reload_check.json',dict(passed=True,max_abs_difference=0.,checkpoint_sha256=sha256(path)))
        selected.append(dict(seed=seed,checkpoint=str(path),checkpoint_sha256=sha256(path),validation=p['validation']))
    immutable(root/'complete.json',dict(passed=True,candidates=148,seed_candidate_artifacts=444,winner=winner,selected=selected,
        plan_sha256=sha256(root/'plan.json'),test_predictions=False))
    print(dict(winner=winner),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('action',choices=('plan','run','verify')); p.add_argument('--root',required=True); a=p.parse_args()
    if a.action=='plan': plan(a.root)
    elif a.action=='run': run(a.root)
    else: verify(a.root)

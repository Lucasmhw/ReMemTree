"""Check every fine-tuning run, fixed reference, sample pool and validation decision."""
from pathlib import Path
import numpy as np
import torch
from rememtree.context import scores
from rememtree.data import load_dataset, Scaler
from rememtree.sampling import temporal_pool
from rememtree.solar_refinement import nonnegative
from rememtree.utils import sha256
from audit_exchange_readout import local_path
from evaluate_spectrum_study import validate_run
from run_solar_refinement import configuration, SEEDS
from run_solar_study import read


def audit(project,root,data_root):
    project,root=Path(project),Path(root); plan=read(root/'plan.json')
    for name,expected in plan['source_sha256'].items():
        if sha256(project/name)!=expected: raise ValueError('Frozen source changed: '+name)
    for name,expected in plan['files_sha256'].items():
        if sha256(local_path(project,name))!=expected: raise ValueError('Baseline validation input changed')
    segments,recomputed_scaler,info=load_dataset('solar_energy',data_root,64,4,1000.)
    first_parent=torch.load(local_path(project,plan['parents'][0]['checkpoint']),map_location='cpu',weights_only=True)
    scaler=Scaler.from_dict(first_parent['data_manifest']['scaler'])
    np.testing.assert_allclose(recomputed_scaler.mean,scaler.mean,rtol=1e-12,atol=1e-14)
    np.testing.assert_allclose(recomputed_scaler.std,scaler.std,rtol=1e-12,atol=1e-14)
    truth=(segments['val'].raw[4:]-scaler.mean)/scaler.std
    derived=[]
    for row in plan['baseline_validation']:
        with np.load(root/'baseline_validation'/str(row['seed'])/'predictions.npz') as a:
            np.testing.assert_allclose(a['y_true'],truth,rtol=1e-12,atol=1e-14)
            np.testing.assert_array_equal(a['target_date'],segments['val'].dates[4:].astype(str))
            raw=scores(a['y_pred'],a['y_true']); projected=scores(nonnegative(a['y_pred'],scaler.mean,scaler.std),a['y_true'])
            if raw!=row['raw'] or projected!=row['projected']: raise ValueError('Fixed baseline validation metric differs')
            derived.append(projected)
    if plan['selection_normalizers']!={k:float(np.mean([r[k] for r in derived])) for k in ('mse','mae')}: raise ValueError('Validation normalizer differs')
    checked=set()
    def check(row,candidate,seed,stage,key):
        cfg=configuration(plan,candidate,seed,stage)
        if row['config']!=cfg or row['key']!=key or row['candidate']!=candidate: raise ValueError('Planned run differs')
        directory=root/'training'/key; summary=validate_run(directory,cfg)
        if summary!=row['summary'] or row['score']!=summary['best_val_selection_score']: raise ValueError('Training summary differs')
        pool=np.load(directory/'training_origin_ids.npy'); np.testing.assert_array_equal(pool,temporal_pool(36788,cfg['sample_fraction'],cfg['sample_seed']))
        if summary['pool_sha256']!=sha256(directory/'training_origin_ids.npy') or summary['total_steps']!=cfg['steps']: raise ValueError('Sampling/step identity differs')
        checkpoint=torch.load(directory/'checkpoint.pt',map_location='cpu',weights_only=True)
        parent_path=local_path(project,cfg['parent_checkpoint'])
        if sha256(parent_path)!=cfg['parent_checkpoint_sha256']: raise ValueError('Parent changed')
        parent=torch.load(parent_path,map_location='cpu',weights_only=True)
        for name in ('base_weight','start','mid','stop','left','right','l1'):
            if not torch.equal(parent['state_dict'][name],checkpoint['state_dict'][name]): raise ValueError('Fixed reference/tree changed: '+name)
        for name in ('sha256','columns','boundaries'):
            if checkpoint['data_manifest'][name]!=info[name]: raise ValueError('Data/scaler changed')
        if checkpoint['data_manifest']['scaler']!=scaler.to_dict(): raise ValueError('Saved scaler differs')
        if checkpoint['parent_checkpoint_sha256']!=cfg['parent_checkpoint_sha256'] or checkpoint['training_config']!=cfg: raise ValueError('Fine-tuning provenance differs')
        with np.load(directory/'validation_predictions.npz') as a:
            np.testing.assert_allclose(a['truth'],truth,rtol=1e-12,atol=1e-14)
            if scores(a['prediction'],a['truth'])!=summary['deployment_validation']: raise ValueError('Deployment validation metric differs')
            if cfg['nonnegative_output'] and np.any(a['prediction'] < -scaler.mean/scaler.std-1e-12): raise ValueError('Physical output bound violated')
        checked.add(key)
    first=read(root/'selections/stage1.json')
    if [r['candidate'] for r in first['candidates']]!=list(range(8)): raise ValueError('Screen coverage differs')
    for row in first['candidates']: check(row,row['candidate'],SEEDS[0],'stage1',f"stage1/candidate_{row['candidate']:02d}")
    survivors=[]; families=set()
    for row in sorted(first['candidates'],key=lambda r:(r['score'],r['candidate'])):
        family=row['config']['training_loss'],row['config']['nonnegative_output']
        if family in families: continue
        survivors.append(row['candidate']); families.add(family)
        if len(survivors)==2: break
    if first['survivors']!=survivors: raise ValueError('Promotion differs')
    second=read(root/'selections/stage2.json')
    if [r['candidate'] for r in second['candidates']]!=survivors: raise ValueError('Full-data candidate coverage differs')
    for row in second['candidates']: check(row,row['candidate'],SEEDS[0],'stage2',f"stage2/candidate_{row['candidate']:02d}")
    winner=min(second['candidates'],key=lambda r:(r['score'],r['candidate'])); own=read(root/'selections/own.json')
    if own['winner']!=winner['candidate'] or second['winner']!=winner['candidate'] or [r['seed'] for r in own['selected']]!=list(SEEDS): raise ValueError('Final choice differs')
    for row in own['selected']:
        key=winner['key'] if row['seed']==SEEDS[0] else f"replicate_{row['seed']}"
        check(row,winner['candidate'],row['seed'],'stage2',key)
    if checked!={p.parent.relative_to(root/'training').as_posix() for p in (root/'training').rglob('training_summary.json')} or len(checked)!=12:
        raise ValueError('Unaccounted trainings')
    statuses=[read(p) for p in (root/'status').rglob('*.json')]
    if len(statuses)!=12 or any(r['state']!='complete' for r in statuses): raise ValueError('Incomplete job statuses')
    if read(root/'complete.json')!=dict(passed=True,jobs=12,plan_sha256=sha256(root/'plan.json'),test_predictions=False): raise ValueError('Completion identity differs')
    return dict(passed=True,training_runs=12,sampled_pools=12,fixed_references_unchanged=True,winner=winner['candidate'],training_plan_sha256=sha256(root/'plan.json')),own['selected']

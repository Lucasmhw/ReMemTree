"""Read training/validation artifacts only; never load test metrics or predictions."""
from pathlib import Path
import csv,hashlib,json
ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).parent
DATASETS=('etth1','exchange_rate','illness','ecb_fx8','weather_clean','etth2')
BASELINES=('DLinear','PatchTST','iTransformer','TSMixer','TimeMixer')
inputs={}
def read(p):
    p=Path(p);inputs[str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest()
    return json.loads(p.read_text(encoding='utf-8'))
def rows(p):
    p=Path(p);inputs[str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest()
    return list(csv.DictReader(p.open(encoding='utf-8',newline='')))
def local(p,root):
    s=str(p).replace('\\','/')
    if s.startswith('/root/autodl-tmp/'):
        return ROOT/s.removeprefix('/root/autodl-tmp/')
    return root/s
records=[]
for ds in DATASETS:
    own=ROOT/'ReMemTree-dataset/results/dataset_refinement'/ds/ds
    selection=read(own/'selection.json');weight=local(selection['winner']['checkpoint'],ROOT/'ReMemTree-dataset')
    methods=[('ReMemTree-phase3',weight.parent,selection)]
    for method in BASELINES:
        if ds=='etth2':project=ROOT/'ReMemTree-next';suite=project/'results/confirmation/baselines'
        else:
            project=ROOT/'ReMemTree'
            suite=project/('results/weather_clean/baselines' if ds=='weather_clean' else 'results/timemixer' if method=='TimeMixer' else 'results/ecb' if ds=='ecb_fx8' else 'results/main')
        selected=read(suite/'training'/f'{ds}_D4'/method/'selection.json')
        methods.append((method,local(selected['winner']['checkpoint'],project).parent,selected))
    for method,folder,selection in methods:
        config=read(folder/'config.json');summary=read(folder/'training_summary.json');log=rows(folder/'train_log.csv')
        metric='val_selection_score' if method=='ReMemTree-phase3' else 'val_selection_mse' if config.get('selection_metric')=='standardized_unclipped_mse' else 'val_mse'
        vals=[r for r in log if r.get(metric) not in ('',None)]
        best=min(vals,key=lambda r:float(r[metric]));last=vals[-1]
        record={'dataset':ds,'method':method,'training_folder':str(folder.relative_to(ROOT)),
          'config':{k:config.get(k) for k in ('lookback','clip','ridge','base_mode','training_loss','selection_metric','lr','steps','validate_every','batch_size','baseline_batch_size','burn_in','score_length','feature_dim','state_dim','r_b','r_c','l2','baseline_l2','device')},
          'candidates':len(selection['candidates']),'logged_steps':len(log),'validation_points':len(vals),
          'best_step':int(best['step']),'stored_best_step':summary['best_step'],'last_step':int(last['step']),
          'native_validation_field':metric,'best_native_validation':float(best[metric]),'last_native_validation':float(last[metric]),
          'last_to_best_native_ratio':float(last[metric])/float(best[metric]),
          'first_train_coordinate_mse':float(log[0]['train_mse']),'last_train_coordinate_mse':float(log[-1]['train_mse']),
          'read_test_predictions':False}
        assert record['best_step']==record['stored_best_step'],record
        records.append(record)
output={'scope':'Only saved training/config/selection/validation logs; test files never opened.',
        'record_count':len(records),'records':records,'inputs_sha256':inputs}
(OUT/'protocol_training_audit.json').write_text(json.dumps(output,indent=2),encoding='utf-8')
for ds in DATASETS:
    own=next(r for r in records if r['dataset']==ds and r['method']=='ReMemTree-phase3')
    print(ds,own['config'],'best/last',own['best_step'],own['last_step'])
print('Verified records',len(records),'source files',len(inputs))

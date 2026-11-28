"""Build transparent CSV/Markdown summaries from completed real evaluations."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from rememtree.utils import save_json, sha256
sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_artifacts import verify_evaluation


def summarize(results,output):
    rows=[];evidence=[];originals={};task_signatures={}
    for path in sorted(Path(results).rglob('metrics.json')):
        metric=json.loads(path.read_text(encoding='utf-8'))
        if metric.get('suite_role')!='benchmark': continue
        audit=verify_evaluation(path)
        task=(metric['dataset'],metric['horizon'])
        signature={key:audit[key] for key in ('task_signature','truth_sha256','origin_sha256')}
        if task in task_signatures and task_signatures[task]!=signature:
            raise ValueError(f'Cannot pool different input/target/normalization tasks under {task}')
        task_signatures[task]=signature
        originals[(metric['dataset'],metric['horizon'],metric['model'],metric['seed'])]=metric
        row={k:metric.get(k) for k in ['dataset','model','seed','horizon','mse','mae','raw_mse',
            'model_mse','resource_cost','total_objective','peak_algorithm_payload_bytes','wall_seconds',
            'controller_seconds','n_origins','data_sha256','checkpoint_sha256']}
        row['artifact_path']=str(path.parent)
        rows.append(row)
        evidence.append(audit)
    if not rows: raise ValueError('No completed benchmark evaluations found')
    frame=pd.DataFrame(rows)
    if frame.duplicated(['dataset','horizon','model','seed']).any():
        raise ValueError('Duplicate task/model/seed: do not silently pool configurations')
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    frame.to_csv(output/'run_metrics.csv',index=False)
    grouped=frame.groupby(['dataset','horizon','model'],sort=True).agg(
        seeds=('seed','nunique'),mse_mean=('mse','mean'),mse_sd=('mse','std'),
        mae_mean=('mae','mean'),resource_mean=('resource_cost','mean'),
        objective_mean=('total_objective','mean'),payload_bytes_mean=('peak_algorithm_payload_bytes','mean'))
    grouped.to_csv(output/'aggregate_metrics.csv')
    lines=['# 已完成运行结果（不代表整个预设套件已经完成）','',
        '本表自动读取真实运行产物。MSE/MAE 对训练集尺度标准化、但未裁剪的测试真值计算。',
        '± 是独立随机种子的样本标准差，不是时间点独立假设下的置信区间。不同数据集单独训练。',
        '预设套件先在首个随机种子上依据有界尺度验证 MSE 选训练配置，复用该次赢家，再训练其他种子；不根据测试分数调参。一次预测输出 t+D 的一个向量。训练步数与候选范围较小，不能据此宣称完整论文基线复现或 SOTA。','',
        '| 数据集 | 提前量 D | 执行方式/模型 | 种子数 | MSE（均值±标准差） | MAE |',
        '|---|---:|---|---:|---:|---:|']
    for (dataset,horizon,model),r in grouped.iterrows():
        deviation='—' if pd.isna(r.mse_sd) else f'{r.mse_sd:.5f}'
        lines.append(f'| {dataset} | {horizon} | {model} | {int(r.seeds)} | {r.mse_mean:.5f} ± {deviation} | {r.mae_mean:.5f} |')
    lines += ['','## 同一 checkpoint 的完整标量费用比较','',
        '下表总目标 = 有界模型尺度的累计平方误差 + 存储字时租金 + 声明的工作量代理费用；包含控制器及反馈档案。它不是美元、物理 RAM 或真实 FLOPs。',
        '比值小于 1 才表示在当前明示价格下更低；参数/数据/种子严格配对。现代神经基线没有校准同一成本核，因此不填零费用。','',
        '| 数据集 | 自适应 / 全驻留总目标 | 自适应 / 统一4步回放总目标 | 自适应 / 统一16步回放总目标 |',
        '|---|---:|---:|---:|']
    ratios=[];unpaired=[]
    for (dataset,horizon),g in frame.groupby(['dataset','horizon']):
        pivot=g.pivot(index='seed',columns='model',values='total_objective')
        vals=[]
        for ref in ['full_retain','uniform_4','uniform_16']:
            if 'adaptive' in pivot and ref in pivot:
                pair=pivot[['adaptive',ref]].dropna()
                adaptive_seeds=set(g.loc[g.model=='adaptive','seed'])
                reference_seeds=set(g.loc[g.model==ref,'seed'])
                if adaptive_seeds!=reference_seeds:
                    unpaired.append({'dataset':dataset,'horizon':horizon,'reference':ref,
                        'reason':'Different available seed sets; no selectively paired cost ratio reported',
                        'adaptive_seeds':sorted(adaptive_seeds),'reference_seeds':sorted(reference_seeds)})
                    vals.append('—')
                    continue
                for seed in pair.index:
                    a=originals[(dataset,horizon,'adaptive',seed)]
                    b=originals[(dataset,horizon,ref,seed)]
                    for key in ('checkpoint_sha256','data_sha256','column_order','n_origins'):
                        if a[key]!=b[key]:
                            raise ValueError(f'Unmatched {key} in cost comparison {dataset}/{seed}/{ref}')
                    for key in ('lambda_M','lambda_C','K','W','H','epoch_blocks','lookback','clip'):
                        if a['config'].get(key)!=b['config'].get(key):
                            raise ValueError(f'Unmatched cost/configuration {key} in {dataset}/{seed}/{ref}')
                    if a.get('work_unit_model')!=b.get('work_unit_model'):
                        raise ValueError(f'Unmatched operation-price definitions in {dataset}/{seed}/{ref}')
                    if b['total_objective']<=0:
                        raise ValueError('Cost-ratio denominator must be strictly positive')
                value=float((pair.adaptive/pair[ref]).mean()) if len(pair) else float('nan')
                vals.append(f'{value:.4f}' if np.isfinite(value) else '—')
                if np.isfinite(value): ratios.append({'dataset':dataset,'horizon':horizon,'reference':ref,
                    'mean_paired_objective_ratio':value,'seeds':len(pair),'strictly_better_mean':value<1})
            else:vals.append('—')
        lines.append(f'| {dataset} (D={horizon}) | '+' | '.join(vals)+' |')
    diagnostics=[]
    for path in sorted(Path(results).rglob('diagnostics_summary.json')):
        diagnostics.append({'path':str(path),'summary':json.loads(path.read_text())})
    save_json(output/'evidence_manifest.json',{'evaluations':evidence,'paired_objective_comparisons':ratios,
        'unpaired_objective_comparisons':unpaired,
        'heldout_predictions_checked':sum(row['predictions_checked'] for row in evidence),
        'diagnostics':diagnostics,'warning':'Finite checks do not prove universal theoretical claims.'})
    lines += ['','## 审计边界','',
        '- `run_metrics.csv` 保留每一项成绩和原始产物路径，`aggregate_metrics.csv` 保留汇总。',
        '- `evidence_manifest.json` 保存指标文件哈希、重载核对和诊断结果。',
        '- 公开卫生 ILI 不是患者级临床数据；不声称临床有效性。',
        '- 系统理论依赖有界预测任务、冻结权重、外生观测、规范恢复协议及精确算术；当前 float64 数值检查不是形式化证明。',
        '- 调试开启会影响实测速度；批处理基线吞吐不与逐起点在线延迟混为同一个指标。','']
    (output/'RESULTS.md').write_text('\n'.join(lines),encoding='utf-8')
    print(f'Summarized {len(frame)} real benchmark evaluations to {output}')
    return frame

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--results',default='results');p.add_argument('--output',default='reports')
    a=p.parse_args();summarize(a.results,a.output)

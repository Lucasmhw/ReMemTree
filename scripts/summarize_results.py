"""Build transparent CSV/Markdown summaries from completed real evaluations."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from rememtree.utils import save_json, sha256
sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_artifacts import verify_evaluation


COMPARISON_SCOPES = ('matched_inputs', 'forecast_task')
PRIMARY_SCALE = 'train_standardized_unclipped_per_coordinate'


def _array_hash(array, dtype):
    value = np.ascontiguousarray(array, dtype=dtype)
    return hashlib.sha256(str(value.shape).encode() + value.tobytes()).hexdigest()


def fixed_prediction_rule(metric):
    """Identify actual evaluator behavior without matching arbitrary name suffixes.

    A recorded execution variant overrides display labels. Exact legacy labels
    are accepted only when that field is absent; custom labels are not guessed.
    """
    variants = {'persistence', 'persistence_raw'}
    if metric.get('execution_variant') is not None:
        variant = metric['execution_variant']
        return variant if isinstance(variant, str) and variant in variants else None
    if metric.get('model_family') in {'TSLib', 'Foundation'}:
        return None
    exact_legacy_labels = {
        'persistence': 'persistence', 'persistence_raw': 'persistence_raw',
        'FullBasis/persistence': 'persistence',
        'FullBasis/persistence_raw': 'persistence_raw',
    }
    return exact_legacy_labels.get(metric.get('model'))


def comparison_identity(path, metric, audit):
    """Separate the scored task from the information supplied to a predictor.

    verify_evaluation has already recomputed all metric scales and verified the
    individual artifact. Here exact cross-run identities prohibit pooling two
    different target series that happen to have similar summary metrics.
    """
    folder = Path(path).parent
    manifest = json.loads((folder / 'data_manifest.json').read_text(encoding='utf-8'))
    config, scale = metric.get('config', {}), manifest['scaler']
    protocol = metric.get('protocol', {})
    if not isinstance(protocol, dict):
        raise ValueError(f'Input protocol must be a mapping: {folder}')
    for key, value in [('lookback', manifest['lookback']), ('clip', scale['clip'])]:
        if key in config and config[key] != value:
            raise ValueError(f'Input metadata {key} disagrees with saved data manifest: {folder}')
    if not isinstance(metric.get('data_sha256'), str) or not metric['data_sha256']:
        raise ValueError(f'Missing dataset hash for comparison: {folder}')
    with np.load(folder / 'predictions.npz', allow_pickle=False) as data:
        targets = {
            'raw_truth_sha256': _array_hash(data['raw_y_true'], '<f8'),
            'target_index_sha256': _array_hash(data['target_index'], '<i8'),
            'target_date_sha256': hashlib.sha256(json.dumps(
                data['target_date'].astype(str).tolist(), ensure_ascii=False).encode('utf-8')).hexdigest(),
        }
    task_signature = {
        'data_sha256': metric['data_sha256'], 'columns': manifest['columns'],
        'boundaries': manifest['boundaries'], 'horizon': manifest['horizon'],
        'split': metric['split'], 'mean': scale['mean'], 'std': scale['std'],
        'metric_scale': PRIMARY_SCALE, 'truth_sha256': audit['truth_sha256'],
        'origin_sha256': audit['origin_sha256'], **targets,
    }
    # Native Chronos context is selected inside build_contexts, independently of
    # the manifest's lookback used for common split/target construction.
    rule = fixed_prediction_rule(metric)
    input_scale = ('raw' if rule == 'persistence_raw' else 'bounded') if rule else protocol.get('input_scale', 'bounded')
    if input_scale not in {'bounded', 'raw'}:
        raise ValueError(f'Unknown declared input scale: {folder}')
    context_length = 1 if rule else int(protocol.get('context_length', manifest['lookback']))
    if context_length < 1:
        raise ValueError(f'Invalid effective context length: {folder}')
    zero_shot = not rule and metric.get('task_specific_training') is False
    if metric.get('model_family') == 'Foundation' and not zero_shot:
        raise ValueError(f'Foundation artifact must explicitly disclose task-specific training: {folder}')
    basis = metric.get('basis', config.get('basis'))
    if basis is None:
        basis = 'contrast' if metric.get('graph_zero_sum') is True else 'not_applicable_or_unrecorded'
    checkpoint_basis = basis
    checkpoint_selection = 'none_zero_shot' if zero_shot else config.get('selection_metric', 'model_scale')
    disclosure = {
        'lookback': manifest['lookback'], 'checkpoint_lookback': manifest['lookback'],
        'context_length': context_length,
        'clip': scale['clip'], 'input_clip': None if input_scale == 'raw' else scale['clip'],
        'input_scale': input_scale,
        'input_padding': ('none_current_observation' if rule else
                          'observed_only_no_padding' if input_scale == 'raw' else 'left_zero_padding'),
        'basis': 'not_applicable_fixed_rule' if rule else basis,
        'checkpoint_basis': checkpoint_basis, 'zero_shot': zero_shot,
        'fixed_rule': rule is not None,
        'prediction_rule': ('last_raw_observation' if rule == 'persistence_raw' else
                            'last_bounded_observation' if rule == 'persistence' else 'not_fixed_rule'),
        'selection_metric': 'none_fixed_rule' if rule else checkpoint_selection,
        'checkpoint_selection_metric': checkpoint_selection,
        'metric_scale': PRIMARY_SCALE,
        'pretrained_budget_matched': metric.get('pretrained_budget_comparable_to_supervised'),
        'pretrained_data_overlap': metric.get('pretrained_data_overlap', 'not_reported'),
    }
    input_signature = {key: disclosure[key] for key in
        ('lookback', 'context_length', 'clip', 'input_clip', 'input_scale', 'input_padding')}
    # Keep the complete previous scaler signature, including clipping, rather
    # than weakening the historical default when adding forecast_task.
    input_signature['original_task_signature'] = audit['task_signature']
    return task_signature, input_signature, disclosure


def summarize(results,output,comparison_scope='matched_inputs',exclude_datasets=(),exclusion_reason=''):
    if comparison_scope not in COMPARISON_SCOPES:
        raise ValueError(f'Unknown comparison scope: {comparison_scope}')
    rows=[];evidence=[];originals={};task_signatures={};original_protocols={}
    input_signatures={}
    records=[(path,json.loads(path.read_text(encoding='utf-8')))
             for path in sorted(Path(results).rglob('metrics.json'))]
    excluded=set((exclude_datasets,) if isinstance(exclude_datasets,str) else exclude_datasets)
    available={metric.get('dataset') for _,metric in records}
    if excluded-available:
        raise ValueError(f'Unknown excluded dataset names: {sorted(excluded-available)}')
    reason=exclusion_reason or (
        'Explicit user-requested Weather cleaning protocol: retain original archives, present weather_clean; no score-based selection.'
        if excluded=={'weather'} else 'Explicit caller-selected presentation scope; no automatic score-based selection.')
    excluded_records=[{'dataset':metric['dataset'],'metrics':str(path.resolve()),
        'metrics_sha256':sha256(path),'suite_role':metric.get('suite_role')}
        for path,metric in records if metric.get('dataset') in excluded]
    exclusion={'datasets':sorted(excluded),'reason':reason if excluded else '',
        'run_count':len(excluded_records),'runs':excluded_records,
        'benchmark_run_count':sum(row['suite_role']=='benchmark' for row in excluded_records),
        'scope':'presentation only; original artifacts unchanged; benchmark artifacts still verified'}
    excluded_audits=[]
    for path,metric in records:
        if metric.get('suite_role')!='benchmark': continue
        audit=verify_evaluation(path)
        if metric['dataset'] in excluded:
            excluded_audits.append(audit)
            continue
        task=(metric['dataset'],metric['horizon'])
        signature,inputs,disclosure=comparison_identity(path,metric,audit)
        if task in task_signatures and task_signatures[task]!=signature:
            raise ValueError(f'Cannot pool different forecast target/data/normalization tasks under {task}')
        if comparison_scope=='matched_inputs' and task in input_signatures and input_signatures[task]!=inputs:
            raise ValueError(f'Cannot pool different inputs under {task} with matched_inputs; '
                             'explicit forecast_task is required for a disclosed performance-only comparison')
        task_signatures[task]=signature
        input_signatures.setdefault(task,inputs)
        originals[(metric['dataset'],metric['horizon'],metric['model'],metric['seed'])]=metric
        original_protocols[(metric['dataset'],metric['horizon'],metric['model'],metric['seed'])]=disclosure
        row={k:metric.get(k) for k in ['dataset','model','seed','horizon','mse','mae','raw_mse',
            'model_mse','resource_cost','total_objective','peak_algorithm_payload_bytes','wall_seconds',
            'controller_seconds','n_origins','data_sha256','checkpoint_sha256']}
        row['artifact_path']=str(path.parent)
        row.update(disclosure)
        row['comparison_scope']=comparison_scope
        rows.append(row)
        audit.update(comparison_scope=comparison_scope,forecast_task_signature=signature,
                     input_signature=inputs,input_protocol_disclosure=disclosure)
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
    # A different clip changes bounded truth. Keep individual scores for audit,
    # but never create a cross-protocol bounded-objective performance table.
    if comparison_scope=='forecast_task':
        grouped=grouped.drop(columns='objective_mean')
    grouped.to_csv(output/'aggregate_metrics.csv')
    lines=['# 已完成运行结果（不代表整个预设套件已经完成）','',
        '本表自动读取真实运行产物。MSE/MAE 对训练集尺度标准化、但未裁剪的测试真值计算。',
        '监督模型的 ± 是训练随机种子的样本标准差，不是时间点独立假设下的置信区间。监督模型按数据集分别训练；零样本模型不进行本任务训练。持久预测是固定规则，其 checkpoint 种子标签不构成固定规则的独立重新训练。',
        '监督套件在验证集选择预声明候选，再按既定种子训练；具体选择尺度列在下面的协议表，不能把所有套件都说成有界 MSE 选模。零样本方法使用外部预训练权重，不进行本任务训练，其预训练预算和数据重叠风险另列。一次预测评分 t+D 的一个向量。训练步数与候选范围较小，不能据此宣称完整论文基线复现或 SOTA。',
        f'比较范围：`{comparison_scope}`。同一任务已核验数据哈希、列顺序、划分边界、训练 mean/std、未裁剪标准化/原始真值及全部起点、目标索引和目标日期一致。',
        ('`forecast_task` 允许不同历史窗口、裁剪、结构基和外部预训练。这是同一预测任务的性能比较，不是隔离架构影响的因果实验；不得从此表声称输入信息或总训练预算相等。'
         if comparison_scope=='forecast_task' else
         '`matched_inputs` 还要求输入窗口、有效上下文、裁剪及预处理一致；架构、优化和预训练预算仍可能不同，不自动构成架构因果结论。'),'',
        '| 数据集 | 提前量 D | 执行方式/模型 | 种子数 | MSE（均值±标准差） | MAE |',
        '|---|---:|---|---:|---:|---:|']
    for (dataset,horizon,model),r in grouped.iterrows():
        deviation='—' if pd.isna(r.mse_sd) else f'{r.mse_sd:.5f}'
        lines.append(f'| {dataset} | {horizon} | {model} | {int(r.seeds)} | {r.mse_mean:.5f} ± {deviation} | {r.mae_mean:.5f} |')
    lines += ['','## 各运行的输入、结构与训练协议','',
        '`lookback`/`checkpoint_lookback` 是数据构造与来源 checkpoint 的窗口记录，实际上下文单独列出；例如 native_raw512 可与 lookback=32 并存。持久预测只读当前一个观测，实际上下文为 1，无历史补齐。clip 是有界审计标签的阈值；原单位持久预测的 input_clip 为无，不能把来源标签阈值误称为输入裁剪。',
        '`persistence_raw` 与 `FullBasis/persistence_raw` 是同一个未裁剪最后值规则，两个标签仅保留不同来源 checkpoint 的归档身份，不是两个独立预测方法；basis 对固定规则不适用，来源基另列。none_fixed_rule 表示固定规则没有神经参数选模；来源 checkpoint 的选择尺度保留在逐运行 CSV 中，不能移植成该规则的训练过程。',
        '同一行列出的种子共享所披露协议；原始逐运行记录全部保留在 run_metrics.csv。zero-shot=true 表示本任务无训练，不表示从未预训练或已排除数据污染。重复零样本种子不是独立重新训练。','',
        '| 数据集 / D | 模型 | 种子 | 来源 lookback | 实际上下文 | 审计标签 clip / 输入 clip | 输入尺度 / 补齐 | 实际 basis / 来源 basis | 固定规则 | zero-shot | 预测器选择尺度 |',
        '|---|---|---|---:|---:|---|---|---|---|---|---|']
    disclosure_columns=['dataset','horizon','model','lookback','context_length','clip','input_clip',
                        'input_scale','input_padding','basis','checkpoint_basis','fixed_rule','prediction_rule','zero_shot','selection_metric']
    for values,g in frame.groupby(disclosure_columns,sort=True,dropna=False):
        item=dict(zip(disclosure_columns,values))
        input_clip='无' if pd.isna(item['input_clip']) else f"{item['input_clip']:g}"
        seeds=', '.join(str(int(seed)) for seed in sorted(g.seed.unique()))
        lines.append(f"| {item['dataset']} / {item['horizon']} | {item['model']} | {seeds} | "
            f"{item['lookback']} | {item['context_length']} | {item['clip']:g} / {input_clip} | "
            f"{item['input_scale']} / {item['input_padding']} | {item['basis']} / {item['checkpoint_basis']} | "
            f"{item['prediction_rule']} | {str(bool(item['zero_shot'])).lower()} | {item['selection_metric']} |")
    if frame.zero_shot.any():
        lines += ['', '零样本预训练披露：']
        for model,g in frame.loc[frame.zero_shot].groupby('model',sort=True):
            for overlap in sorted(g.pretrained_data_overlap.unique()):
                lines.append(f'- {model}：{overlap}；预训练预算不与监督训练步数相等。')
    lines += ['','## 同一 checkpoint 的完整标量费用比较','',
        '下表总目标 = 有界模型尺度的累计平方误差 + 存储字时租金 + 声明的工作量代理费用；包含控制器及反馈档案。它不是美元、物理 RAM 或真实 FLOPs。',
        '比值小于 1 才表示在当前明示价格下更低；参数/数据/种子严格配对。这里只比较原 adaptive 与其同 checkpoint 执行对照，不将 FullBasis 或不同裁剪标签的有界总目标与原模型混排。现代神经基线没有校准同一成本核，因此不填零费用。',
        '单运行 CSV 保留 total_objective 供审计；它不是跨 clip 的可比指标。forecast_task 汇总 CSV 不输出 objective_mean。','',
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
                if len(pair)!=len(adaptive_seeds):
                    raise ValueError(f'Incomplete numeric cost evidence in {dataset}/{horizon}/{ref}; '
                                     'no selectively paired cost ratio allowed')
                for seed in pair.index:
                    a=originals[(dataset,horizon,'adaptive',seed)]
                    b=originals[(dataset,horizon,ref,seed)]
                    for key in ('checkpoint_sha256','data_sha256','column_order','n_origins'):
                        if a[key]!=b[key]:
                            raise ValueError(f'Unmatched {key} in cost comparison {dataset}/{seed}/{ref}')
                    if a.get('basis')!=b.get('basis'):
                        raise ValueError(f'Unmatched basis in cost comparison {dataset}/{seed}/{ref}')
                    if original_protocols[(dataset,horizon,'adaptive',seed)]!=original_protocols[(dataset,horizon,ref,seed)]:
                        raise ValueError(f'Unmatched input/basis protocol in cost comparison {dataset}/{seed}/{ref}')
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
    if excluded:
        lines[2:2]=[f"展示排除：{sorted(excluded)}；共 {len(excluded_records)} 个运行目录，其中 {len(excluded_audits)} 个 benchmark 仍完成审计。理由：{reason}",
                    '这只是最终展示范围，未修改或删除原指标。完整排除源路径与哈希见 evidence_manifest.json。','']
    diagnostics=[];excluded_diagnostics=[]
    excluded_folders={Path(row['metrics']).parent for row in excluded_records}
    for path in sorted(Path(results).rglob('diagnostics_summary.json')):
        data_manifest=path.parent/'data_manifest.json'
        if (path.parent.resolve() in excluded_folders or
            (excluded and data_manifest.is_file() and json.loads(data_manifest.read_text(encoding='utf-8')).get('dataset') in excluded)):
            excluded_diagnostics.append(str(path.resolve()))
            continue
        diagnostics.append({'path':str(path),'summary':json.loads(path.read_text())})
    save_json(output/'evidence_manifest.json',{'comparison_scope':comparison_scope,
        'dataset_exclusion':exclusion,'excluded_benchmark_evaluations':excluded_audits,
        'excluded_diagnostics':excluded_diagnostics,
        'verified_benchmark_count_including_excluded':len(evidence)+len(excluded_audits),
        'primary_metric_scale':PRIMARY_SCALE,'evaluations':evidence,'paired_objective_comparisons':ratios,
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
    p.add_argument('--comparison-scope',choices=COMPARISON_SCOPES,default='matched_inputs',
                   help='forecast_task explicitly permits different input protocols after exact target/scaler matching')
    p.add_argument('--exclude-datasets',nargs='*',default=[],
                   help='Explicit presentation-only scope, e.g. weather after user-requested weather_clean correction; originals still verified')
    p.add_argument('--exclusion-reason',default='',help='Record the explicit protocol/user reason; never choose exclusions from scores')
    a=p.parse_args();summarize(a.results,a.output,a.comparison_scope,a.exclude_datasets,a.exclusion_reason)

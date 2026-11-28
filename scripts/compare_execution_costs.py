"""Strict same-checkpoint execution-cost comparisons from verified artifacts.

This script does not train, predict, replay, or select a controller. It reports
original and FullBasis adaptive/adaptive_tuned trajectories against their own
full-retain/uniform-replay trajectories. Missing evidence never becomes zero.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from rememtree.utils import save_json, sha256

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_artifacts import verify_evaluation


DEFAULT_SEEDS = (20261127, 20261128, 20261129)
FAMILIES = {'original': '', 'FullBasis': 'FullBasis/'}
ADAPTIVE = ('adaptive', 'adaptive_tuned')
REFERENCES = ('full_retain', 'uniform_4', 'uniform_16')
LEDGER_RTOL = LEDGER_ATOL = 5e-9
PAIR_FIELDS = [
    'dataset', 'horizon', 'family', 'model', 'reference', 'seed', 'status', 'reason',
    'model_path', 'reference_path', 'checkpoint_sha256', 'data_sha256', 'basis', 'clip',
    'lookback', 'lambda_M', 'lambda_C', 'model_controller_config', 'reference_controller_config',
    'model_audit_normalizer_G', 'reference_audit_normalizer_G',
    'model_loss_sse', 'reference_loss_sse', 'loss_delta',
    'model_memory_word_steps', 'reference_memory_word_steps', 'memory_word_steps_delta',
    'model_work_units', 'reference_work_units', 'work_units_delta',
    'model_memory_bill', 'reference_memory_bill', 'memory_bill_delta',
    'model_work_bill', 'reference_work_bill', 'work_bill_delta',
    'model_resource_cost', 'reference_resource_cost', 'resource_cost_delta', 'resource_ratio',
    'model_total_objective', 'reference_total_objective', 'total_objective_delta', 'total_objective_ratio',
    'model_ledger_absolute_difference', 'reference_ledger_absolute_difference', 'ratio_note',
]


class MissingCostEvidence(Exception):
    """Valid prediction artifact without all declared numerical cost evidence."""


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    ensure_ascii=False).encode('utf-8')).hexdigest()


def array_hash(value, dtype):
    array = np.ascontiguousarray(value, dtype=dtype)
    return hashlib.sha256(str(array.shape).encode() + array.tobytes()).hexdigest()


def finite_nonnegative(value, label, folder):
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not np.isfinite(value) or value < 0:
        raise ValueError(f'Invalid nonnegative cost quantity {label}: {folder}')
    return float(value)


@dataclass
class Run:
    folder: Path
    metric: dict
    audit: dict
    manifest: dict

    @property
    def key(self):
        m = self.metric
        return m['dataset'], int(m['horizon']), m['model'], int(m['seed'])

    def task_identity(self):
        with np.load(self.folder / 'predictions.npz', allow_pickle=False) as data:
            extra = {
                'raw_truth': array_hash(data['raw_y_true'], '<f8'),
                'model_truth': array_hash(data['model_y_true'], '<f8'),
                'target_index': array_hash(data['target_index'], '<i8'),
                'target_date': canonical_hash(data['target_date'].astype(str).tolist()),
            }
        return {
            'data_sha256': self.metric['data_sha256'],
            'task_signature': self.audit['task_signature'],
            'truth_sha256': self.audit['truth_sha256'],
            'origin_sha256': self.audit['origin_sha256'],
            'column_order': self.metric['column_order'],
            'n_origins': self.metric['n_origins'], 'split': self.metric['split'], **extra,
        }

    def billing_definition(self):
        metric = self.metric
        work = metric.get('work_unit_model')
        if not isinstance(work, dict) or not work.get('unit_definition'):
            raise MissingCostEvidence('missing explicit work-unit definition')
        required = ('checkpoint_io_priced', 'state_deletion_allowance_in_update_units',
                    'cost_caveat', 'initialization_caveat')
        absent = [key for key in required if key not in metric]
        if absent:
            raise MissingCostEvidence('missing billing scope fields: ' + ', '.join(absent))
        # G bounds an audit estimate, and may vary with policy buffer choices.
        # It is not a definition of one work unit or the monetary/resource price.
        return {'work_unit_model': {key: value for key, value in work.items() if key != 'G'},
                **{key: metric[key] for key in required}, 'payload_word_bytes': 8}

    def ledger(self):
        metric, config = self.metric, self.metric['config']
        required = ('resource_cost', 'total_objective', 'model_sse_sum',
                    'total_operation_units', 'cleanup_retained_payload_word_steps')
        absent = [key for key in required if metric.get(key) is None]
        absent += [key for key in ('lambda_M', 'lambda_C') if config.get(key) is None]
        if absent:
            raise MissingCostEvidence('missing/null cost fields: ' + ', '.join(absent))
        values = {key: finite_nonnegative(metric[key], key, self.folder) for key in required}
        lm, lc = (finite_nonnegative(config[key], key, self.folder) for key in ('lambda_M', 'lambda_C'))
        trace_path = self.folder / 'trace.csv'
        if not trace_path.is_file():
            raise MissingCostEvidence('missing trace.csv for memory-time bill')
        trace = pd.read_csv(trace_path)
        if not {'origin', 'memory_bytes'}.issubset(trace.columns):
            raise MissingCostEvidence('trace.csv lacks origin/memory_bytes')
        with np.load(self.folder / 'predictions.npz', allow_pickle=False) as data:
            origins = data['origin']
        origin = pd.to_numeric(trace.origin, errors='raise').to_numpy()
        memory_bytes = pd.to_numeric(trace.memory_bytes, errors='raise').to_numpy(dtype=float)
        if not np.array_equal(origin, origins):
            raise ValueError(f'Cost trace does not cover exact prediction origins: {self.folder}')
        if not np.isfinite(memory_bytes).all() or (memory_bytes < 0).any():
            raise ValueError(f'Invalid memory trace: {self.folder}')
        memory = float(memory_bytes.sum() / 8 + values['cleanup_retained_payload_word_steps'])
        work = values['total_operation_units']
        memory_bill, work_bill = lm * memory, lc * work
        reconstructed = memory_bill + work_bill
        if not np.isclose(reconstructed, values['resource_cost'], rtol=LEDGER_RTOL, atol=LEDGER_ATOL):
            raise ValueError(f'Cost ledger does not reconstruct resource_cost: {self.folder}')
        if not np.isclose(values['model_sse_sum'] + reconstructed, values['total_objective'],
                          rtol=LEDGER_RTOL, atol=LEDGER_ATOL):
            raise ValueError(f'Cost ledger does not reconstruct total_objective: {self.folder}')
        return {
            'loss_sse': values['model_sse_sum'], 'memory_word_steps': memory,
            'work_units': work, 'memory_bill': memory_bill, 'work_bill': work_bill,
            'resource_cost': values['resource_cost'], 'total_objective': values['total_objective'],
            'ledger_absolute_difference': abs(reconstructed - values['resource_cost']),
            'lambda_M': lm, 'lambda_C': lc, 'trace_sha256': sha256(trace_path),
        }


def controller_settings(run):
    config = run.metric['config']
    fields = ('K', 'W', 'H', 'epoch_blocks', 'eta', 'epsilon', 'requested_config_W', 'effective_buffer_W')
    return {key: config.get(key) for key in fields}


def pair_row(dataset, horizon, family, model, reference, seed, first, second):
    row = {key: None for key in PAIR_FIELDS}
    row.update(dataset=dataset, horizon=horizon, family=family, model=model,
               reference=reference, seed=seed, status='unpaired', reason='')
    for prefix, run in [('model', first), ('reference', second)]:
        if run is not None:
            row[f'{prefix}_path'] = str(run.folder)
            row[f'{prefix}_controller_config'] = json.dumps(controller_settings(run), sort_keys=True)
            row[f'{prefix}_audit_normalizer_G'] = (run.metric.get('work_unit_model') or {}).get('G')
    if first is None or second is None:
        row['reason'] = 'missing ' + '/'.join(name for name, run in [('model', first), ('reference', second)] if run is None)
        return row, None
    a, b = first.metric, second.metric
    row.update(clip=first.manifest['scaler']['clip'], lookback=first.manifest['lookback'],
               basis=a.get('basis', a['config'].get('basis', 'unrecorded')))
    identities = first.task_identity(), second.task_identity()
    mismatched = []
    if a['checkpoint_sha256'] != b['checkpoint_sha256']:
        mismatched.append('checkpoint_sha256')
    if identities[0] != identities[1]:
        mismatched.extend(key for key in identities[0] if identities[0][key] != identities[1][key])
    if a.get('basis', a['config'].get('basis')) != b.get('basis', b['config'].get('basis')):
        mismatched.append('basis')
    for key in ('lookback', 'clip'):
        if a['config'].get(key) != b['config'].get(key):
            mismatched.append(f'config.{key}')
    if mismatched:
        row['reason'] = 'identity mismatch: ' + ', '.join(mismatched)
        return row, None
    try:
        definitions = first.billing_definition(), second.billing_definition()
        ledgers = first.ledger(), second.ledger()
    except MissingCostEvidence as exc:
        row['reason'] = str(exc)
        return row, None
    if definitions[0] != definitions[1]:
        row['reason'] = 'billing definition mismatch'
        return row, None
    if any(ledgers[0][key] != ledgers[1][key] for key in ('lambda_M', 'lambda_C')):
        row['reason'] = 'resource price mismatch'
        return row, None
    row.update(status='paired', checkpoint_sha256=a['checkpoint_sha256'], data_sha256=a['data_sha256'],
               lambda_M=ledgers[0]['lambda_M'], lambda_C=ledgers[0]['lambda_C'])
    for prefix, ledger in zip(('model', 'reference'), ledgers):
        for key in ('loss_sse', 'memory_word_steps', 'work_units', 'memory_bill', 'work_bill',
                    'resource_cost', 'total_objective', 'ledger_absolute_difference'):
            row[f'{prefix}_{key}'] = ledger[key]
    for source, target in [('loss_sse', 'loss_delta'), ('memory_word_steps', 'memory_word_steps_delta'),
                           ('work_units', 'work_units_delta'), ('memory_bill', 'memory_bill_delta'),
                           ('work_bill', 'work_bill_delta'), ('resource_cost', 'resource_cost_delta'),
                           ('total_objective', 'total_objective_delta')]:
        row[target] = ledgers[0][source] - ledgers[1][source]
    notes = []
    for source, target in [('resource_cost', 'resource_ratio'), ('total_objective', 'total_objective_ratio')]:
        if ledgers[1][source] > 0:
            row[target] = ledgers[0][source] / ledgers[1][source]
        else:
            notes.append(f'{target} undefined: reference denominator is zero')
    row['ratio_note'] = '; '.join(notes)
    # Checkpoint hashes differ across training seeds; these target/price/metric
    # identities must not. In particular, never merge different clipping tasks.
    aggregate_signature = {
        'task_identity': identities[0], 'basis': row['basis'],
        'lambda_M': row['lambda_M'], 'lambda_C': row['lambda_C'],
        'billing_definition': definitions[0],
    }
    evidence = {'aggregate_signature': aggregate_signature,
                'model_trace_sha256': ledgers[0]['trace_sha256'],
                'reference_trace_sha256': ledgers[1]['trace_sha256']}
    return row, evidence


def compare(results, output, expected_seeds=DEFAULT_SEEDS, exclude_datasets=(), exclusion_reason=''):
    seeds = tuple(int(seed) for seed in expected_seeds)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError('Expected seeds must be an explicit nonempty unique list')
    runs, audits = {}, []
    records = [(path,read(path)) for path in sorted(Path(results).rglob('metrics.json'))]
    excluded = set((exclude_datasets,) if isinstance(exclude_datasets,str) else exclude_datasets)
    available = {metric.get('dataset') for _,metric in records}
    if excluded-available:
        raise ValueError(f'Unknown excluded dataset names: {sorted(excluded-available)}')
    reason = exclusion_reason or (
        'Explicit user-requested Weather cleaning protocol: retain original archives, present weather_clean; no score-based selection.'
        if excluded=={'weather'} else 'Explicit caller-selected presentation scope; no automatic score-based selection.')
    excluded_records = [{'dataset':metric['dataset'],'metrics':str(path.resolve()),
        'metrics_sha256':sha256(path),'suite_role':metric.get('suite_role')}
        for path,metric in records if metric.get('dataset') in excluded]
    exclusion = {'datasets':sorted(excluded),'reason':reason if excluded else '',
        'run_count':len(excluded_records),'runs':excluded_records,
        'benchmark_run_count':sum(row['suite_role']=='benchmark' for row in excluded_records),
        'scope':'presentation only; original artifacts unchanged; benchmark artifacts still verified'}
    excluded_audits=[]
    known_models = {prefix + name for prefix in FAMILIES.values() for name in (*ADAPTIVE, *REFERENCES)}
    for path,metric in records:
        if metric.get('suite_role') != 'benchmark':
            continue
        audit = verify_evaluation(path)
        if metric['dataset'] in excluded:
            excluded_audits.append(audit)
            continue
        run = Run(path.parent, metric, audit, read(path.parent / 'data_manifest.json'))
        for key, value in [('lookback', run.manifest['lookback']), ('clip', run.manifest['scaler']['clip'])]:
            if key in metric['config'] and metric['config'][key] != value:
                raise ValueError(f'Configuration disagrees with manifest {key}: {path.parent}')
        if run.key in runs:
            raise ValueError(f'Duplicate benchmark task/model/seed: {run.key}')
        runs[run.key] = run
        audits.append(audit)
    if not audits:
        raise ValueError('No verified benchmark evaluations found')
    tasks = sorted({(r.key[0], r.key[1], family) for r in runs.values()
                    for family, prefix in FAMILIES.items()
                    if r.key[2] in {prefix + name for name in (*ADAPTIVE, *REFERENCES)}})
    rows, groups, pair_evidence = [], [], []
    for dataset, horizon, family in tasks:
        prefix = FAMILIES[family]
        for policy in ADAPTIVE:
            model = prefix + policy
            for reference_policy in REFERENCES:
                reference = prefix + reference_policy
                model_seeds = {key[3] for key in runs if key[:3] == (dataset, horizon, model)}
                reference_seeds = {key[3] for key in runs if key[:3] == (dataset, horizon, reference)}
                considered_seeds = sorted(set(seeds) | model_seeds | reference_seeds)
                current, signatures = [], []
                for seed in considered_seeds:
                    row, evidence = pair_row(dataset, horizon, family, model, reference, seed,
                        runs.get((dataset, horizon, model, seed)), runs.get((dataset, horizon, reference, seed)))
                    rows.append(row)
                    current.append(row)
                    if evidence:
                        signatures.append(canonical_hash(evidence['aggregate_signature']))
                        pair_evidence.append({'dataset': dataset, 'horizon': horizon, 'model': model,
                                              'reference': reference, 'seed': seed, **evidence})
                complete = (model_seeds == reference_seeds == set(seeds)
                            and all(row['status'] == 'paired' for row in current)
                            and len(set(signatures)) == 1)
                reasons = []
                if model_seeds != set(seeds) or reference_seeds != set(seeds):
                    reasons.append('available seed sets differ from the full explicitly expected set')
                reasons.extend(sorted({row['reason'] for row in current if row['status'] != 'paired'}))
                if len(set(signatures)) > 1:
                    reasons.append('clip/scaler/target/billing definitions differ across seeds; no cross-protocol average')
                group = {'dataset': dataset, 'horizon': horizon, 'family': family, 'model': model,
                         'reference': reference, 'expected_seeds': list(seeds),
                         'model_seeds': sorted(model_seeds), 'reference_seeds': sorted(reference_seeds),
                         'paired_seeds': [row['seed'] for row in current if row['status'] == 'paired'],
                         'complete': complete, 'reason': '; '.join(reasons),
                         'aggregation': None}
                if complete:
                    stats = {}
                    for key in ('loss_delta', 'memory_bill_delta', 'work_bill_delta',
                                'resource_cost_delta', 'total_objective_delta',
                                'resource_ratio', 'total_objective_ratio'):
                        values = [row[key] for row in current]
                        stats['mean_' + key] = float(np.mean(values)) if all(v is not None for v in values) else None
                    ratios = [row['total_objective_ratio'] for row in current]
                    stats['sd_total_objective_ratio'] = (float(np.std(ratios, ddof=1))
                        if len(ratios) > 1 and all(v is not None for v in ratios) else None)
                    stats['clip'] = current[0]['clip']
                    stats['basis'] = current[0]['basis']
                    stats['lambda_M'], stats['lambda_C'] = current[0]['lambda_M'], current[0]['lambda_C']
                    group['aggregation'] = stats
                groups.append(group)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    csv_path = output / 'execution_cost_pairs.csv'
    with csv_path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=PAIR_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    report = {
        'schema_version': 1, 'results_root': str(Path(results).resolve()),
        'expected_seeds': list(seeds), 'evaluations_verified': len(audits),
        'dataset_exclusion':exclusion,'excluded_benchmark_evaluations':excluded_audits,
        'evaluations_verified_including_excluded':len(audits)+len(excluded_audits),
        'noncomparison_models_verified': sorted({key[2] for key in runs if key[2] not in known_models}),
        'pair_rows': len(rows), 'matched_pair_rows': sum(row['status'] == 'paired' for row in rows),
        'complete_groups': sum(group['complete'] for group in groups), 'groups': groups,
        'evaluations': audits, 'paired_evidence': pair_evidence,
        'pairs_csv_sha256': sha256(csv_path),
        'ledger_tolerance': {'rtol': LEDGER_RTOL, 'atol': LEDGER_ATOL},
        'definition': 'bounded model-scale SSE + lambda_M * numerical float64-word-time payload + lambda_C * declared operation units, including recorded initialization and feedback tail; not total physical hardware cost',
        'ratio_definition': 'unweighted mean of per-seed model/reference ratios over exactly all expected seeds; zero denominators remain null',
        'no_partial_seed_averages': True, 'no_cross_clip_averages': True,
        'controller_settings_allowed_to_differ': ['epoch_blocks', 'eta', 'epsilon', 'K', 'W', 'H'],
        'not_a_new_experiment': True,
    }
    save_json(output / 'execution_cost_report.json', report)
    lines = [
        '# 同 checkpoint 的执行费用配对报告', '',
        '本报告只读取并核验已完成的 benchmark 预测，不重跑控制器、不调参，也不重新选择有利价格。',
        '总目标 = 有界模型尺度累计平方误差 + 存储字时账单 + 声明工作量账单。',
        '存储按 sum(trace.memory_bytes/8) 加反馈尾部载荷计；工作量取含初始化/收尾的 total_operation_units。逐文件核验 resource_cost = λM×存储字时 + λC×工作量。',
        '这些是数值载荷与标量工作代理，不是完整硬件 RAM、真实 FLOPs、能耗或美元；未定价磁盘 I/O、Python/框架开销仍按运行 caveat 解释。',
        f'预先要求的完整种子集合：{list(seeds)}。均值只在两侧恰好拥有完整集合、每个配对有效且目标/clip/计费定义一致时计算；缺失不能通过种子交集平均绕过。',
        '模型分别按原始与 FullBasis 名称配对，不能跨基或跨 clip 混合。E/eta 等控制参数是被比较的执行策略，允许不同，具体配置保留在逐配对 CSV。G 是审计归一化常量，另列而不冒充计费单位。',
        '比值是各种子 model/reference 的算术均值，不是先合并全体账单再求比；小于 1 表示该已实现轨迹在当前声明价格下总目标更低。零分母比值留空，负的差值表示模型一侧更低。',
        '三个种子的标准差不等于 95% 置信区间；本报告没有显著性保证。缺失或冲突原因全部保留在 JSON 和逐配对 CSV。', '',
        '| 数据 / D | 模型 | 参考 | 完整种子 | clip | 平均有界损失差 | 平均存储账单差 | 平均工作账单差 | 平均资源比 | 平均总目标比 | 状态 |',
        '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|',
    ]
    def fmt(value):
        return '—' if value is None else f'{value:.6g}'
    if excluded:
        lines[2:2]=[f"展示排除：{sorted(excluded)}；{len(excluded_records)} 个运行目录，含 {len(excluded_audits)} 个仍已核验的 benchmark。理由：{reason}",
                    '原数据与指标不修改；完整排除路径和哈希保留在 execution_cost_report.json。','']
    for group in groups:
        stat = group['aggregation'] or {}
        columns = [f"{group['dataset']} / {group['horizon']}", group['model'], group['reference'],
                   str(len(seeds)) if group['complete'] else '不完整', fmt(stat.get('clip'))]
        columns += [fmt(stat.get('mean_' + key)) for key in
                    ('loss_delta', 'memory_bill_delta', 'work_bill_delta', 'resource_ratio', 'total_objective_ratio')]
        columns.append('完整配对' if group['complete'] else group['reason'].replace('|', '/'))
        lines.append('| ' + ' | '.join(columns) + ' |')
    lines += ['', '逐配对数据：`execution_cost_pairs.csv`；完整核验与缺失原因：`execution_cost_report.json`。', '']
    (output / 'EXECUTION_COSTS.md').write_text('\n'.join(lines), encoding='utf-8')
    print(f"Verified {len(audits)} evaluations; {report['matched_pair_rows']} valid pairs; "
          f"{report['complete_groups']} complete seed groups. Saved to {output}")
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', default='results')
    parser.add_argument('--output', default='reports/execution_costs')
    parser.add_argument('--expected-seeds', nargs='+', type=int, default=list(DEFAULT_SEEDS))
    parser.add_argument('--exclude-datasets',nargs='*',default=[],
                        help='Explicit presentation-only dataset exclusions; old benchmark artifacts remain verified')
    parser.add_argument('--exclusion-reason',default='',help='Record the user/protocol reason; no automatic score-based selection')
    args = parser.parse_args()
    compare(args.results, args.output, args.expected_seeds, args.exclude_datasets, args.exclusion_reason)

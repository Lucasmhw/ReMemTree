"""Read-only, per-variable raw-unit comparison of two Weather data protocols.

The report compares completed benchmark artifacts, not new predictions. It never
compares standardized errors across the two independently fitted scalers, never
selects seeds by score, and never interprets pipeline changes as a causal effect
of cleaning alone. Source CSVs are required to establish every origin date.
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

from rememtree.data import Scaler, load_dataset
from rememtree.utils import save_json, sha256

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_artifacts import verify_evaluation


DATASETS = ('weather', 'weather_clean')
DEFAULT_SEEDS = (20261127, 20261128, 20261129)
PAIR_FIELDS = ['model', 'horizon', 'seed', 'status', 'reason', 'n_origins',
               'raw_path', 'clean_path', 'raw_checkpoint_sha256', 'clean_checkpoint_sha256',
               'raw_mse_mixed_units', 'clean_mse_mixed_units',
               'raw_mae_mixed_units', 'clean_mae_mixed_units', 'protocol_differences']
VARIABLE_FIELDS = ['model', 'horizon', 'seed', 'variable_index', 'variable', 'n_origins',
                   'raw_mse', 'clean_mse', 'mse_delta', 'raw_mae', 'clean_mae', 'mae_delta']
AGGREGATE_FIELDS = ['model', 'horizon', 'variable_index', 'variable', 'paired_seed_count',
                    'paired_seeds', 'all_available_seeds_paired', 'raw_mse_mean', 'clean_mse_mean',
                    'mse_delta_mean', 'mse_delta_sd', 'raw_mae_mean', 'clean_mae_mean',
                    'mae_delta_mean', 'mae_delta_sd']
PROTOCOL_FIELDS = ('device', 'lookback', 'clip', 'basis', 'lr', 'ridge', 'l2', 'baseline_l2',
                   'feature_dim', 'state_dim', 'd_model', 'd_ff', 'e_layers', 'n_heads',
                   'steps', 'burn_in', 'score_length', 'batch_size', 'baseline_batch_size',
                   'validate_every', 'selection_metric', 'zero_readout_init')
LIMITATIONS = [
    'Only per-variable errors use a single physical unit: MAE in the original column unit; MSE in its square. No unknown unit is invented.',
    'Overall raw_mse/raw_mae are retained only as mixed-unit artifact audit values; no overall improvement percentage or universal physical gain is computed.',
    'The original and cleaned scalers differ. Stored standardized mse/mae and bounded total_objective are never compared here.',
    'This is an end-to-end change in missing-value policy, scale fitting, retraining, validation selection, and possibly device/configuration; it is not a single-factor causal cleaning experiment.',
    'Every common completed seed is retained individually. Method-level means require both sides to equal the full explicitly expected seed set; missing or extra seeds prohibit a partial mean.',
    'Across-seed standard deviation is descriptive, not a confidence interval or significance guarantee. No variable, method, or seed is selected by test error.',
    'Foundation protocols, if present, have no task training: fixed external weights/context and pretraining-overlap uncertainty remain disclosed. Repeated inference seeds are not training replicates.',
]


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(',', ':')).encode()).hexdigest()


def array_hash(value):
    value = np.ascontiguousarray(value)
    if value.dtype.kind in 'US':
        return canonical_hash(value.astype(str).tolist())
    return hashlib.sha256(str(value.shape).encode() + value.dtype.str.encode() + value.tobytes()).hexdigest()


def write_csv(path, fields, rows):
    with Path(path).open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


@dataclass
class Run:
    folder: Path
    metric: dict
    manifest: dict
    audit: dict
    arrays: dict
    origin_dates: np.ndarray
    disclosure: dict

    @property
    def key(self):
        m = self.metric
        return m['model'], int(m['horizon']), int(m['seed'])

    def target_identity(self):
        return {'columns': self.manifest['columns'], 'boundaries': self.manifest['boundaries'],
                'split': self.metric['split'], 'horizon': self.metric['horizon'],
                'origin_dates': array_hash(self.origin_dates),
                **{key: array_hash(self.arrays[key]) for key in
                   ('origin', 'target_index', 'target_date', 'raw_y_true')}}


def training_disclosure(folder, metric, manifest, audit):
    # The checkpoint's actual local parent is already resolved and hash checked
    # by verify_evaluation, including REMEMTREE_ARTIFACT_PATH_MAP if configured.
    parent = Path(audit['path_resolution']['checkpoint']['actual_path']).parent
    config_path, summary_path = parent / 'config.json', parent / 'training_summary.json'
    config = read(config_path) if config_path.is_file() else None
    summary = read(summary_path) if summary_path.is_file() else {}
    no_training = metric.get('task_specific_training') is False
    if config is not None:
        for key in ('dataset', 'horizon', 'seed'):
            if key in config and config[key] != metric[key]:
                raise ValueError(f'Training metadata identity mismatch {key}: {folder}')
    if summary.get('checkpoint_sha256') not in (None, metric['checkpoint_sha256']):
        raise ValueError(f'Training summary checkpoint identity mismatch: {folder}')
    # A missing training file is disclosed, not silently replaced by evaluation
    # device settings (which may describe CPU deployment after GPU training).
    selected = {key: (config or {}).get(key) for key in PROTOCOL_FIELDS}
    if config is not None:
        selected['selection_metric'] = summary.get('selection_metric', config.get('selection_metric',
            'not_applicable_zero_shot' if no_training else 'model_scale'))
    return {
        'task_specific_training': not no_training,
        'training_config_available': config is not None,
        'training_config_path': str(config_path) if config_path.is_file() else None,
        'training_config_sha256': sha256(config_path) if config_path.is_file() else None,
        'training_summary_path': str(summary_path) if summary_path.is_file() else None,
        'training_summary_sha256': sha256(summary_path) if summary_path.is_file() else None,
        'training_settings': selected if not no_training else None,
        'training_metadata_note': ('No task training; config is an inference descriptor.' if no_training
            else 'Missing training config: training device/settings remain unknown.' if config is None
            else 'Read training config beside the verified checkpoint; evaluation device is separate.'),
        'evaluation_config': metric.get('config', {}), 'protocol': metric.get('protocol'),
        'best_step': summary.get('best_step', metric.get('best_step')),
        'missing_label_training': summary.get('missing_label_training'),
        'scaler': manifest['scaler'], 'missing_label_policy': manifest.get('missing_label_policy'),
        'data_sha256': metric['data_sha256'], 'checkpoint_sha256': metric['checkpoint_sha256'],
        'checkpoint_path_recorded': metric['checkpoint_path'],
        'checkpoint_path_actual': audit['path_resolution']['checkpoint']['actual_path'],
        'metrics_path': str(folder / 'metrics.json'), 'metrics_sha256': audit['metrics_sha256'],
        'predictions_sha256': audit['predictions_sha256'],
        'data_manifest_sha256': sha256(folder / 'data_manifest.json'),
        'weights_sha256': metric.get('weights_sha256'),
        'pretrained_data_overlap': metric.get('pretrained_data_overlap'),
    }


def load_run(path):
    folder = path.parent
    metric, manifest = read(path), read(folder / 'data_manifest.json')
    audit = verify_evaluation(path)
    source_path = Path(audit['path_resolution']['source_csv_actual_path'])
    if not audit['source_targets_verified'] or not source_path.is_file():
        raise ValueError(f'Source CSV required to verify every origin date: {folder}')
    with np.load(folder / 'predictions.npz', allow_pickle=False) as data:
        arrays = {key: data[key].copy() for key in
                  ('raw_y_true', 'raw_y_pred', 'origin', 'target_index', 'target_date')}
        saved_origin_dates = data['origin_date'].astype(str) if 'origin_date' in data else None
    arrays['target_date'] = arrays['target_date'].astype(str)
    # Use the same loader rather than raw CSV row positions: the legacy loader
    # can drop leading incomplete rows. Its origin index is a processed index.
    scale = manifest['scaler']
    segments, _, actual_manifest = load_dataset(metric['dataset'], source_path.parent,
        manifest['lookback'], metric['horizon'], scale['clip'], manifest.get('max_channels'),
        manifest.get('split', 'ratio'), Scaler.from_dict(scale))
    segment = segments[metric['split']]
    origin_dates = segment.dates[:segment.n_origins].astype(str)
    if (actual_manifest['sha256'] != metric['data_sha256']
            or len(origin_dates) != len(arrays['origin'])):
        raise ValueError(f'Source changed or origin-date coverage differs: {folder}')
    if saved_origin_dates is not None and not np.array_equal(saved_origin_dates, origin_dates):
        raise ValueError(f'Saved origin dates differ from source: {folder}')
    return Run(folder, metric, manifest, audit, arrays, origin_dates,
               training_disclosure(folder, metric, manifest, audit))


def differences(raw, clean):
    a, b = raw.disclosure, clean.disclosure
    keys = ('training_settings', 'task_specific_training', 'best_step', 'scaler',
            'missing_label_policy', 'missing_label_training', 'protocol')
    result = {key: {'raw': a[key], 'clean': b[key]} for key in keys if a[key] != b[key]}
    if a['evaluation_config'] != b['evaluation_config']:
        ca, cb = a['evaluation_config'], b['evaluation_config']
        result['evaluation_config'] = {key: {'raw': ca.get(key), 'clean': cb.get(key)}
                                      for key in sorted(set(ca) | set(cb)) if ca.get(key) != cb.get(key)}
    return result


def paired_rows(raw, clean):
    mismatched = []
    for key in ('columns', 'boundaries'):
        if raw.manifest[key] != clean.manifest[key]: mismatched.append(key)
    for key in ('origin', 'target_index', 'target_date', 'raw_y_true'):
        if not np.array_equal(raw.arrays[key], clean.arrays[key]): mismatched.append(key)
    if not np.array_equal(raw.origin_dates, clean.origin_dates): mismatched.append('origin_date')
    if raw.metric['split'] != clean.metric['split'] or raw.key != clean.key:
        mismatched.append('task/method/seed')
    if mismatched:
        raise ValueError('Weather pair identity mismatch: ' + ', '.join(mismatched)
                         + f'; {raw.folder} <-> {clean.folder}')
    errors = [run.arrays['raw_y_pred'] - run.arrays['raw_y_true'] for run in (raw, clean)]
    mse = [np.mean(error**2, axis=0) for error in errors]
    mae = [np.mean(np.abs(error), axis=0) for error in errors]
    model, horizon, seed = raw.key
    return [{'model': model, 'horizon': horizon, 'seed': seed, 'variable_index': j,
             'variable': name, 'n_origins': len(raw.arrays['origin']),
             'raw_mse': float(mse[0][j]), 'clean_mse': float(mse[1][j]),
             'mse_delta': float(mse[1][j] - mse[0][j]),
             'raw_mae': float(mae[0][j]), 'clean_mae': float(mae[1][j]),
             'mae_delta': float(mae[1][j] - mae[0][j])}
            for j, name in enumerate(raw.manifest['columns'])]


def compare(results, output, expected_seeds=DEFAULT_SEEDS):
    seeds = tuple(int(seed) for seed in expected_seeds)
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError('Expected seeds must be a nonempty unique collection')
    seeds = tuple(sorted(seeds))
    root, output = Path(results).resolve(), Path(output).resolve()
    runs = {dataset: {} for dataset in DATASETS}
    skipped, audits = [], []
    for path in sorted(root.rglob('metrics.json')):
        metric = read(path)
        if metric.get('dataset') not in DATASETS: continue
        if metric.get('suite_role') != 'benchmark':
            skipped.append({'metrics': str(path), 'metrics_sha256': sha256(path),
                            'reason': 'not benchmark', 'suite_role': metric.get('suite_role')})
            continue
        run = load_run(path)  # Corrupt, partial, or failed evidence cannot disappear.
        if run.key in runs[metric['dataset']]:
            raise ValueError(f'Duplicate Weather benchmark identity: {metric["dataset"]} {run.key}')
        runs[metric['dataset']][run.key] = run
        audits.append(run.audit)
    observed_keys = set(runs['weather']) | set(runs['weather_clean'])
    if not observed_keys:
        raise ValueError('No completed Weather benchmark artifacts found')
    tasks = {key[:2] for key in observed_keys}
    keys = sorted(observed_keys | {(model, horizon, seed) for model, horizon in tasks for seed in seeds})
    rows, variables, evidence = [], [], []
    for model, horizon, seed in keys:
        key = model, horizon, seed
        raw, clean = (runs[dataset].get(key) for dataset in DATASETS)
        row = {field: None for field in PAIR_FIELDS}
        row.update(model=model, horizon=horizon, seed=seed, status='unpaired', reason='')
        for prefix, run in [('raw', raw), ('clean', clean)]:
            if run is not None:
                row[prefix + '_path'] = str(run.folder)
                row[prefix + '_checkpoint_sha256'] = run.metric['checkpoint_sha256']
                # These are audit values ONLY: no cross-unit overall delta/ratio.
                row[prefix + '_mse_mixed_units'] = run.metric['raw_mse']
                row[prefix + '_mae_mixed_units'] = run.metric['raw_mae']
        if raw is None or clean is None:
            row['reason'] = 'missing completed benchmark counterpart: ' + '/'.join(
                dataset for dataset, run in [('weather', raw), ('weather_clean', clean)] if run is None)
        else:
            variables.extend(paired_rows(raw, clean))
            row.update(status='paired', n_origins=len(raw.arrays['origin']),
                       protocol_differences=json.dumps(differences(raw, clean), ensure_ascii=False, sort_keys=True))
            evidence.append({'model': model, 'horizon': horizon, 'seed': seed,
                             'target_identity': raw.target_identity(),
                             'raw': raw.disclosure, 'clean': clean.disclosure,
                             'protocol_differences': differences(raw, clean)})
        rows.append(row)
    aggregates, groups = [], []
    for model, horizon in sorted({key[:2] for key in keys}):
        seed_sets = {dataset: sorted(key[2] for key in runs[dataset] if key[:2] == (model, horizon))
                     for dataset in DATASETS}
        common = sorted(set(seed_sets['weather']) & set(seed_sets['weather_clean']))
        signatures = {canonical_hash(runs['weather'][model, horizon, seed].target_identity())
                      for seed in common}
        # All seeds must forecast the same raw-unit task, even though their
        # independently chosen network configurations/checkpoints may differ.
        if len(signatures) > 1:
            raise ValueError(f'Weather raw target task differs across common seeds: {model} D={horizon}')
        group = {'model': model, 'horizon': horizon, 'available_seeds': seed_sets,
                 'all_common_seeds_retained': True, 'paired_seeds': common,
                 'missing_raw_seeds': sorted(set(seed_sets['weather_clean']) - set(seed_sets['weather'])),
                 'missing_clean_seeds': sorted(set(seed_sets['weather']) - set(seed_sets['weather_clean'])),
                 'all_available_seeds_paired': seed_sets['weather'] == seed_sets['weather_clean'],
                 'expected_seeds': list(seeds),
                 'complete': seed_sets['weather'] == seed_sets['weather_clean'] == list(seeds),
                 'missing_expected_raw_seeds': sorted(set(seeds) - set(seed_sets['weather'])),
                 'missing_expected_clean_seeds': sorted(set(seeds) - set(seed_sets['weather_clean'])),
                 'extra_raw_seeds': sorted(set(seed_sets['weather']) - set(seeds)),
                 'extra_clean_seeds': sorted(set(seed_sets['weather_clean']) - set(seeds)),
                 'status': 'complete_expected_seed_sets' if seed_sets['weather'] == seed_sets['weather_clean'] == list(seeds)
                           else 'incomplete_or_unexpected_seed_sets_no_aggregate',
                 'scope_note': 'No method-level average unless both sides exactly equal all explicitly expected seeds.'}
        groups.append(group)
        names = runs['weather'][model, horizon, common[0]].manifest['columns'] if group['complete'] else []
        for j, name in enumerate(names):
            current = [v for v in variables if (v['model'], v['horizon'], v['variable_index']) == (model, horizon, j)]
            if sorted(v['seed'] for v in current) != common:
                raise AssertionError('Internal aggregation lost or duplicated a common seed')
            item = {'model': model, 'horizon': horizon, 'variable_index': j, 'variable': name,
                    'paired_seed_count': len(common), 'paired_seeds': json.dumps(common),
                    'all_available_seeds_paired': group['all_available_seeds_paired']}
            for key in ('raw_mse', 'clean_mse', 'mse_delta', 'raw_mae', 'clean_mae', 'mae_delta'):
                item[key + '_mean'] = float(np.mean([v[key] for v in current]))
            for key in ('mse_delta', 'mae_delta'):
                item[key + '_sd'] = float(np.std([v[key] for v in current], ddof=1)) if len(common) > 1 else None
            aggregates.append(item)
    # Write only after every pair and every seed task passes identity checks.
    output.mkdir(parents=True, exist_ok=True)
    files = {'pairs': ('weather_cleaning_pairs.csv', PAIR_FIELDS, rows),
             'variables': ('weather_cleaning_per_variable.csv', VARIABLE_FIELDS, variables),
             'aggregate': ('weather_cleaning_aggregate.csv', AGGREGATE_FIELDS, aggregates)}
    output_hashes = {}
    for kind, (name, fields, values) in files.items():
        write_csv(output / name, fields, values)
        output_hashes[kind] = {'path': str(output / name), 'sha256': sha256(output / name)}
    report = {'schema_version': 1, 'results_root': str(root), 'datasets': list(DATASETS),
              'comparison': 'raw-unit end-to-end pipeline change; not standardized error or single-factor causality',
              'delta_definition': 'clean minus raw; negative means lower error for that variable only',
              'expected_seeds': list(seeds),
              'seed_aggregation': 'mean only when both sides exactly match all expected seeds; every common seed remains in per-seed CSV without partial averages',
              'variable_units': 'MAE: original column unit; MSE: square of original column unit; units not inferred',
              'evaluations_verified': len(audits), 'paired_count': len(evidence),
              'unpaired_count': sum(row['status'] != 'paired' for row in rows),
              'groups': groups, 'paired_evidence': evidence, 'evaluations': audits,
              'run_metadata': [{'dataset': dataset, 'model': run.key[0], 'horizon': run.key[1],
                                'seed': run.key[2], **run.disclosure}
                               for dataset in DATASETS for run in runs[dataset].values()],
              'skipped_nonbenchmark': skipped, 'outputs': output_hashes, 'limitations': LIMITATIONS,
              'not_a_new_experiment': True, 'standardized_errors_compared': False,
              'overall_mixed_unit_improvement_computed': False}
    save_json(output / 'weather_cleaning_report.json', report)
    lines = ['# Weather 清洗前后的逐变量原单位对照', '',
        '**这是端到端流程变化，不是清洗单因素因果实验。新旧标准化 MSE 不可直接比较。**',
        '变化包含缺失规则、重新拟合训练尺度、重新训练、验证集重选，以及可能不同的设备和超参数。',
        '只用每变量原单位 MSE/MAE：MSE 的单位是原单位的平方，MAE 是原单位。负的差值表示清洗流程在该变量误差较低。',
        '不把温度、风速等不同物理单位混合成通用改善百分比；逐配对 CSV 的整体 raw_mse/raw_mae 仅供混合单位账目核对，不作为统一物理收益。',
        f'预期种子：{list(seeds)}。逐种子记录保留全部共同已完成种子；方法均值仅在两侧都恰好拥有全部预期种子时计算，否则不作部分种子平均。标准差不是置信区间或显著性证据。',
        '原/新 checkpoint、训练设备、clip、lookback、选择尺度、来源与配置哈希见 JSON；缺失训练元数据保持未知，绝不由推理设备推断训练设备。', '',
        '## 配对覆盖', '', '| 方法 / D | 原种子 | 新种子 | 全部共同种子 | 状态 |', '|---|---|---|---|---|']
    for g in groups:
        lines.append(f"| {g['model']} / {g['horizon']} | {g['available_seeds']['weather']} | {g['available_seeds']['weather_clean']} | {g['paired_seeds']} | {g['status']} |")
    lines += ['', '## 每变量平均误差及成对变化', '',
        '| 方法 / D | 变量 | 共同种子数 | 原 MSE | 新 MSE | MSE 差 | 原 MAE | 新 MAE | MAE 差 |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for v in aggregates:
        values = [f"{v['model']} / {v['horizon']}", v['variable'].replace('|', '/'), str(v['paired_seed_count'])]
        values += [f"{v[key + '_mean']:.7g}" for key in ('raw_mse', 'clean_mse', 'mse_delta', 'raw_mae', 'clean_mae', 'mae_delta')]
        lines.append('| ' + ' | '.join(values) + ' |')
    lines += ['', '## 缺失配对', '', '| 方法 / D / seed | 原因 |', '|---|---|']
    for row in rows:
        if row['status'] != 'paired':
            lines.append(f"| {row['model']} / {row['horizon']} / {row['seed']} | {row['reason']} |")
    lines += ['', '逐种子逐变量数值：`weather_cleaning_per_variable.csv`；完整预期种子组的逐变量汇总：`weather_cleaning_aggregate.csv`。',
              '逐配对清单与混合单位审计值：`weather_cleaning_pairs.csv`；全部证据与协议差异：`weather_cleaning_report.json`。', '']
    (output / 'WEATHER_CLEANING.md').write_text('\n'.join(lines), encoding='utf-8')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', default='results')
    parser.add_argument('--output', default='reports/weather_cleaning')
    parser.add_argument('--expected-seeds', nargs='+', type=int, default=list(DEFAULT_SEEDS))
    args = parser.parse_args()
    result = compare(args.results, args.output, args.expected_seeds)
    print(f"Verified {result['evaluations_verified']} evaluations; {result['paired_count']} pairs; {result['unpaired_count']} missing counterparts.")

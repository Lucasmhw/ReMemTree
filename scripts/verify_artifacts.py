"""Verify metric scales and actual held-out prediction reload evidence.

A training/validation reload report is not test evidence. Artifact checks are
not a substitute for rerunning code when artifacts themselves are untrusted.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from rememtree.utils import save_json, sha256
from rememtree.artifact_paths import load_path_map


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _equal_metric(metric, key, actual, path):
    reported = metric.get(key)
    _require(isinstance(reported, (int, float)) and np.isfinite(reported),
             f"Missing/nonfinite {key}: {path}")
    _require(np.isclose(actual, reported, rtol=1e-10, atol=1e-12),
             f"Saved predictions disagree with {key}: {path}")


def verify_evaluation(path, expected=None, checkpoint=None, allow_running=False, path_map=None):
    """Verify one evaluation, optionally against a specific suite job identity."""
    path = Path(path)
    if path.is_dir():
        path = path / "metrics.json"
    folder = path.parent
    mapping=load_path_map(path_map)
    _require(not (folder / "failure.json").exists(), f"Failed evaluation retained: {folder}")
    status = folder / "job_status.json"
    if status.exists() and not allow_running:
        _require(_read(status).get("status") == "complete", f"Incomplete evaluation job: {folder}")
    metric = _read(path)
    for key, value in (expected or {}).items():
        if key == "config":
            for cfg_key, cfg_value in value.items():
                _require(metric.get("config", {}).get(cfg_key) == cfg_value,
                         f"Evaluation configuration mismatch {cfg_key}: {folder}")
        else:
            _require(metric.get(key) == value, f"Evaluation identity mismatch {key}: {folder}")
    split = metric.get("split")
    _require(split in {"val", "test"}, f"Held-out split missing/invalid: {folder}")
    if metric.get("suite_role") == "benchmark":
        _require(split == "test", f"Benchmark artifact is not test evaluation: {folder}")
    manifest = _read(folder / "data_manifest.json")
    _require(metric.get("data_sha256") == manifest.get("sha256"), f"Dataset hash mismatch: {folder}")
    _require(metric.get("dataset") == manifest.get("dataset"), f"Dataset identity mismatch: {folder}")
    _require(metric.get("column_order") == manifest.get("columns"), f"Column order mismatch: {folder}")
    _require(metric.get("horizon") == manifest.get("horizon"), f"Task horizon mismatch: {folder}")
    cfg = metric.get("config", {})
    for key in ("dataset", "seed", "horizon"):
        _require(cfg.get(key) == metric.get(key), f"Metric/config task mismatch {key}: {folder}")
    checkpoint_reference=checkpoint if checkpoint is not None else metric['checkpoint_path']
    checkpoint_resolution=mapping.resolve(checkpoint_reference)
    actual_checkpoint=checkpoint_resolution.path
    _require(actual_checkpoint.is_file(), f"Referenced checkpoint unavailable: {actual_checkpoint}")
    checkpoint_hash = sha256(actual_checkpoint)
    _require(metric.get("checkpoint_sha256") == checkpoint_hash, f"Checkpoint hash mismatch: {folder}")
    data_resolution=mapping.resolve(cfg.get('data_root','data'))
    source_path=data_resolution.path/f"{metric['dataset']}.csv"
    if data_resolution.mapping_applied:
        _require(source_path.resolve().is_relative_to(data_resolution.path.resolve()),
                 f'Mapped source CSV escaped its explicit data directory: {source_path}')
    if mapping.enabled:
        _require(source_path.is_file(), f'Path mapping requires source CSV verification; source unavailable: {source_path}')
    if source_path.is_file():
        _require(sha256(source_path) == manifest["sha256"], f"Source CSV hash mismatch: {folder}")

    with np.load(folder / "predictions.npz", allow_pickle=False) as values:
        required = {"y_true", "y_pred", "model_y_true", "model_y_pred", "raw_y_true", "raw_y_pred",
                    "origin", "target_index", "target_date"}
        _require(required.issubset(values.files), f"Missing prediction arrays: {folder}")
        truth, prediction = values["y_true"], values["y_pred"]
        _require(truth.ndim == 2 and truth.shape == prediction.shape and len(truth) > 0,
                 f"Invalid prediction shape: {folder}")
        T, p = truth.shape
        _require(metric.get("n_origins") == T and len(manifest["columns"]) == p,
                 f"Prediction count/dimension mismatch: {folder}")
        for key in required - {"origin", "target_index", "target_date"}:
            _require(values[key].shape == truth.shape and np.isfinite(values[key]).all(),
                     f"Nonfinite or misshaped prediction array {key}: {folder}")
        for key in ("origin", "target_index", "target_date"):
            _require(values[key].shape == (T,), f"Misshaped prediction indices/dates: {folder}")
        horizon = int(metric["horizon"])
        origin, target = values["origin"], values["target_index"]
        _require(np.issubdtype(origin.dtype, np.integer) and np.issubdtype(target.dtype, np.integer),
                 f"Prediction indices must be integers: {folder}")
        _require(np.all(target - origin == horizon) and np.all(np.diff(origin) == 1),
                 f"Noncausal or noncontiguous target indices: {folder}")
        boundaries = manifest["boundaries"]
        start, stop = boundaries[1:3] if split == "val" else boundaries[2:4]
        _require(origin[0] == start and target[-1] == stop - 1 and T == stop - start - horizon,
                 f"Predictions do not cover the complete held-out task: {folder}")
        scale = manifest["scaler"]
        mean, std = np.asarray(scale["mean"]), np.asarray(scale["std"])
        _require(mean.shape == std.shape == (p,) and np.isfinite(mean).all()
                 and np.isfinite(std).all() and np.all(std > 0), f"Invalid saved scaler: {folder}")
        _require(np.allclose(truth, (values["raw_y_true"] - mean) / std, rtol=1e-10, atol=1e-12),
                 f"Primary truth is clipped or uses a different scaler: {folder}")
        _require(np.allclose(prediction, values["model_y_pred"] * np.sqrt(p), rtol=1e-10, atol=1e-12),
                 f"Prediction scales disagree: {folder}")
        _require(np.allclose(values["raw_y_pred"], prediction * std + mean, rtol=1e-10, atol=1e-12),
                 f"Raw prediction scales disagree: {folder}")
        _require(np.allclose(values["model_y_true"], np.clip(truth, -scale["clip"], scale["clip"]) / np.sqrt(p),
                            rtol=1e-10, atol=1e-12), f"Bounded truth scale disagrees: {folder}")
        if source_path.is_file():
            from rememtree.data import Scaler, load_dataset
            segments, _, source_manifest = load_dataset(
                metric['dataset'], source_path.parent, manifest['lookback'], horizon, scale['clip'],
                manifest.get('max_channels'), manifest.get('split','ratio'), Scaler.from_dict(scale))
            source_segment = segments[split]
            _require(source_manifest['columns'] == manifest['columns']
                     and source_manifest['boundaries'] == manifest['boundaries'],
                     f"Source data protocol mismatch: {folder}")
            _require(np.array_equal(values['raw_y_true'], source_segment.raw[horizon:])
                     and np.array_equal(values['target_date'].astype(str), source_segment.dates[horizon:].astype(str)),
                     f"Held-out labels/dates differ from the actual source CSV: {folder}")
        error = prediction - truth
        model_error = values["model_y_pred"] - values["model_y_true"]
        raw_error = values["raw_y_pred"] - values["raw_y_true"]
        for key, actual in {"mse": np.mean(error ** 2), "mae": np.mean(np.abs(error)),
                            "model_mse": np.mean(model_error ** 2), "model_sse_sum": np.sum(model_error ** 2),
                            "raw_mse": np.mean(raw_error ** 2), "raw_mae": np.mean(np.abs(raw_error))}.items():
            _equal_metric(metric, key, actual, folder)
        if metric.get("resource_cost") is not None:
            _require(np.isfinite(metric["resource_cost"]) and metric["resource_cost"] >= 0,
                     f"Invalid resource cost: {folder}")
            _equal_metric(metric, "total_objective", np.sum(model_error ** 2) + metric["resource_cost"], folder)
        else:
            _require(metric.get("total_objective") is None, f"Uncalibrated resource objective must be null: {folder}")
        truth_hash = hashlib.sha256(np.asarray(truth, dtype="<f8").tobytes()).hexdigest()
        origin_hash = hashlib.sha256(np.asarray(origin, dtype="<i8").tobytes()).hexdigest()

    # TSLib's copied reload_check covers TRAINING validation. Test must use its
    # separately executed evaluation_reload_check, including the actual count.
    baseline = metric.get("model_family") == "TSLib"
    reload_path = folder / ("evaluation_reload_check.json" if baseline else "reload_check.json")
    check = _read(reload_path)
    _require(check.get("passed") is True and check.get("max_abs_diff") == 0
             and check.get("rtol") == 0 and check.get("atol") == 0,
             f"Exact held-out reload failed: {folder}")
    scope = check.get("split") if baseline else check.get("verified_on")
    _require(scope == split and check.get("predictions_checked") == T,
             f"Reload evidence does not cover every {split} prediction: {folder}")
    _require(check.get("checkpoint_sha256") == checkpoint_hash, f"Reload checkpoint hash mismatch: {folder}")
    return {"metrics": str(path), "metrics_sha256": sha256(path),
            "predictions_sha256": sha256(folder / "predictions.npz"),
            "reload_path": str(reload_path), "reload_sha256": sha256(reload_path),
            "reload_verified_on": scope, "predictions_checked": T, "checkpoint_sha256": checkpoint_hash,
            "data_source_file_verified": source_path.is_file(), "truth_sha256": truth_hash,
            "source_targets_verified": source_path.is_file(),
            "origin_sha256": origin_hash, "reload_check": check,
            "path_resolution": {'mapping_enabled':mapping.enabled,
                'recorded_checkpoint_path':metric['checkpoint_path'],
                'checkpoint':checkpoint_resolution.report(),'data_root':data_resolution.report(),
                'source_csv_actual_path':str(source_path.absolute())},
            "task_signature": {key: manifest[key] for key in ("columns", "boundaries", "lookback", "horizon", "scaler")}}


def verify(root,path_map=None):
    mapping=load_path_map(path_map)
    checked = []
    for path in sorted(Path(root).rglob("metrics.json")):
        metric = _read(path)
        if metric.get("suite_role") not in {"benchmark", "sensitivity", "ablation"}:
            continue
        checked.append(verify_evaluation(path,path_map=mapping))
    if not checked:
        raise ValueError("No completed actual experiment artifacts")
    report = {"passed": True, "count": len(checked),
              "heldout_predictions_checked": sum(row["predictions_checked"] for row in checked), "checked": checked}
    save_json(Path(root) / "artifact_verification.json", report)
    print(f"Verified {len(checked)} evaluations and {report['heldout_predictions_checked']} held-out predictions")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", default="results")
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--path-map',help='Read-only JSON mapping of recorded prefixes to local absolute prefixes')
    group.add_argument('--path-map-file',help='UTF-8 JSON path-map file; original artifact JSON is never rewritten')
    args=parser.parse_args()
    mapping=(Path(args.path_map_file).read_text(encoding='utf-8-sig') if args.path_map_file else args.path_map)
    verify(args.results,path_map=mapping)

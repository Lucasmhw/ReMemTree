"""Reload pinned TSLib checkpoints and evaluate validation or test chronologically.

Main MSE/MAE compare train-standardized predictions with UNCLIPPED ground truth.
The bounded training-target scores are separately named model_*. Batched timing
measures throughput, not single-origin online latency. No fictitious zero-cost
resource objective is assigned to unprofiled upstream architectures.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import time

import numpy as np
import psutil
import torch

from .baselines import checkpoint_load_baseline, segment_sequences, predict_baseline
from .data import load_dataset, Scaler
from .utils import CSVLogger, environment, save_json, sha256, seed_everything


RUNTIME_OVERRIDES = {
    "data_root", "device", "threads", "debug", "eval_batch_size", "suite_role", "tslib_root",
}


def baseline_metrics(prediction, segment, scaler):
    """Three explicit scoring scales, with unaltered raw truth retained."""
    prediction = np.asarray(prediction, dtype=np.float64)
    bounded_truth = segment.y[segment.horizon:]
    if prediction.shape != bounded_truth.shape or not np.isfinite(prediction).all():
        raise ValueError("Predictions must be finite and match the target matrix")
    raw_truth = segment.raw[segment.horizon:]
    raw_prediction = scaler.inverse(prediction)
    standardized_truth = (raw_truth - scaler.mean) / scaler.std
    standardized_prediction = prediction * np.sqrt(prediction.shape[1])
    error = standardized_prediction - standardized_truth
    bounded_error = prediction - bounded_truth
    raw_error = raw_prediction - raw_truth
    return {
        "mse": float(np.mean(error ** 2)), "mae": float(np.mean(np.abs(error))),
        "model_mse": float(np.mean(bounded_error ** 2)),
        "model_mae": float(np.mean(np.abs(bounded_error))),
        "model_sse_sum": float(np.sum(bounded_error ** 2)),
        "raw_mse": float(np.mean(raw_error ** 2)), "raw_mae": float(np.mean(np.abs(raw_error))),
        "per_channel_mse": np.mean(error ** 2, axis=0).tolist(),
        "per_channel_mae": np.mean(np.abs(error), axis=0).tolist(),
        "metric_definition": "mse/mae: train-standardized UNCLIPPED target; model_*: clipped/sqrt(p) target; raw_*: original raw targets",
    }


def _synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def evaluate_baseline(checkpoint, output, split_name="test", overrides=None):
    if split_name not in {"val", "test"}:
        raise ValueError("Only held-out validation and test evaluation are supported")
    overrides = dict(overrides or {})
    unexpected = set(overrides) - RUNTIME_OVERRIDES
    if unexpected:
        raise ValueError(f"Evaluation cannot change trained task or architecture: {sorted(unexpected)}")
    checkpoint = Path(checkpoint)
    output = Path(output)
    if output.resolve() == checkpoint.parent.resolve():
        raise ValueError("Use a separate evaluation directory to preserve training artifacts")
    output.mkdir(parents=True, exist_ok=True)
    if (output / "metrics.json").exists():
        raise FileExistsError(f"Completed evaluation exists: {output}")
    initialization_start = time.perf_counter()
    # Construct a new module from disk. Load to CPU first so debug settings are
    # established before this evaluator initializes any CUDA state.
    model, payload = checkpoint_load_baseline(checkpoint, "cpu", overrides.get("tslib_root"))
    cfg = dict(payload["training_config"])
    cfg.update(overrides)
    seed_everything(int(cfg["seed"]), bool(cfg.get("debug", True)), int(cfg.get("threads", 1)))
    device = torch.device(cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
    model.to(device).eval()
    saved_data = payload["data_manifest"]
    scaler = Scaler.from_dict(saved_data["scaler"])
    segments, _, current_data = load_dataset(
        cfg["dataset"], cfg.get("data_root", "data"), model.lookback, model.horizon,
        scaler.clip, cfg.get("max_channels"), cfg.get("split", "ratio"), scaler=scaler,
    )
    for key in ("sha256", "columns", "boundaries", "lookback", "horizon"):
        if current_data[key] != saved_data[key]:
            raise ValueError(f"Evaluation data differs from checkpoint: {key}")
    segment = segments[split_name]
    p, T, horizon = model.p, segment.n_origins, model.horizon
    name = model.baseline_name
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    parameter_bytes = sum(parameter.numel() * parameter.element_size() for parameter in model.parameters())
    buffer_bytes = sum(buffer.numel() * buffer.element_size() for buffer in model.buffers())
    source_manifest = payload["upstream_source"]
    model_config = payload["model_config"]
    best_step = int(payload["best_step"])
    requested_batchsize = int(cfg.get("eval_batch_size", 128))
    if requested_batchsize < 1:
        raise ValueError("eval_batch_size must be positive")
    actual_batchsize = 1 if name == "TimesNet" else requested_batchsize
    cfg.update({"baseline": name, "variant": name, "evaluation_split": split_name,
                "eval_batch_size_actual": actual_batchsize})
    # Test/validation arrays loaded from disk are offline evaluation storage,
    # not a claimed deployment memory bound.
    preprocessing_start = time.perf_counter()
    sequence = segment_sequences(segment)
    preprocessing_seconds = time.perf_counter() - preprocessing_start
    prediction = np.empty((T, p), dtype=np.float64)
    process = psutil.Process()
    rss_before = process.memory_info().rss
    peak_rss = rss_before
    _synchronize(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    initialization_seconds = time.perf_counter() - initialization_start
    evaluation_start = time.perf_counter()
    batch_rows = []
    with torch.inference_mode():
        for batch_id, start in enumerate(range(0, T, actual_batchsize)):
            stop = min(start + actual_batchsize, T)
            _synchronize(device)
            tick = time.perf_counter()
            inputs = torch.as_tensor(sequence[start:stop], device=device)
            result = model(inputs)
            if not torch.isfinite(result).all():
                raise FloatingPointError("Nonfinite held-out baseline prediction")
            prediction[start:stop] = result.cpu().numpy()
            _synchronize(device)
            elapsed = time.perf_counter() - tick
            peak_rss = max(peak_rss, process.memory_info().rss)
            batch_rows.append({
                "batch_id": batch_id, "origin_start": start + segment.global_start,
                "origin_stop_exclusive": stop + segment.global_start, "n_origins": stop - start,
                "batch_seconds": elapsed, "amortized_ms_per_origin": elapsed * 1000 / (stop - start),
                "process_rss_bytes": process.memory_info().rss,
            })
    inference_seconds = time.perf_counter() - evaluation_start
    cuda_peak_allocated = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    cuda_peak_reserved = torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None

    # Independently reload the saved checkpoint again. This check is separately
    # timed and excluded from the first inference-pass throughput measurement.
    reload_start = time.perf_counter()
    del model
    reloaded, _ = checkpoint_load_baseline(checkpoint, device, overrides.get("tslib_root"))
    repeated = predict_baseline(reloaded, segment, batchsize=actual_batchsize)
    reload_delta = float(np.max(np.abs(prediction - repeated), initial=0))
    if not np.array_equal(prediction, repeated):
        raise AssertionError("Independent held-out checkpoint reload changed predictions on this device/batch protocol")
    reload_seconds = time.perf_counter() - reload_start
    del reloaded, repeated

    writing_start = time.perf_counter()
    bounded_truth = segment.y[horizon:]
    raw_truth = segment.raw[horizon:]
    standardized_truth = (raw_truth - scaler.mean) / scaler.std
    standardized_prediction = prediction * np.sqrt(p)
    model_loss = np.sum((prediction - bounded_truth) ** 2, axis=1)
    standardized_loss = np.mean((standardized_prediction - standardized_truth) ** 2, axis=1)
    origin = np.arange(T) + segment.global_start
    np.savez_compressed(
        output / "predictions.npz", y_true=standardized_truth, y_pred=standardized_prediction,
        persistence=segment.y[:T] * np.sqrt(p),
        model_y_true=bounded_truth, model_y_pred=prediction,
        raw_y_true=raw_truth, raw_y_pred=scaler.inverse(prediction),
        origin=origin, target_index=origin + horizon,
        target_date=segment.dates[horizon:].astype(str),
    )
    trace = CSVLogger(output / "trace.csv", ["origin", "target_index", "loss", "standardized_loss",
        "batch_id", "batch_size", "amortized_batch_ms_per_origin", "process_rss_bytes"])
    for i in range(T):
        batch = batch_rows[i // actual_batchsize]
        trace.write({"origin": int(origin[i]), "target_index": int(origin[i] + horizon),
            "loss": float(model_loss[i]), "standardized_loss": float(standardized_loss[i]),
            "batch_id": batch["batch_id"], "batch_size": batch["n_origins"],
            "amortized_batch_ms_per_origin": batch["amortized_ms_per_origin"],
            "process_rss_bytes": batch["process_rss_bytes"]})
    trace.close()
    batches = CSVLogger(output / "batch_trace.csv", list(batch_rows[0]))
    for batch in batch_rows:
        batches.write(batch)
    batches.close()
    save_json(output / "config.json", cfg)
    save_json(output / "data_manifest.json", current_data)
    save_json(output / "environment.json", environment())
    save_json(output / "upstream_source.json", source_manifest)
    save_json(output / "evaluation_reload_check.json", {
        "passed": True, "max_abs_diff": reload_delta, "rtol": 0, "atol": 0,
        "split": split_name, "verified_on": "independently reloaded held-out predictions",
        "predictions_checked": T,
        "checkpoint_sha256": sha256(checkpoint), "batch_size_actual": actual_batchsize,
        "device": str(device), "seconds": reload_seconds,
    })
    for filename in ("train_log.csv", "reload_check.json", "training_summary.json"):
        source = checkpoint.parent / filename
        if source.exists():
            shutil.copy2(source, output / filename)
    writing_seconds = time.perf_counter() - writing_start
    metrics = baseline_metrics(prediction, segment, scaler)
    metrics.update({
        "dataset": cfg["dataset"], "model": name, "model_family": "TSLib",
        "seed": int(cfg["seed"]), "horizon": horizon, "split": split_name,
        "suite_role": cfg.get("suite_role", "debug"), "config": cfg, "n_origins": T,
        "parameters": parameter_count, "parameter_bytes": parameter_bytes, "buffer_bytes": buffer_bytes,
        "checkpoint_sha256": sha256(checkpoint), "checkpoint_path": str(checkpoint),
        "training_run": str(checkpoint.parent), "best_step": best_step,
        "data_sha256": saved_data["sha256"], "column_order": saved_data["columns"],
        "clipping_fraction": current_data["clipped_fraction_by_split"][split_name],
        "upstream_commit": model_config["upstream_commit"], "protocol": model_config["protocol"],
        "requested_batch_size": requested_batchsize, "actual_batch_size": actual_batchsize,
        "wall_seconds": inference_seconds, "initialization_seconds": initialization_seconds,
        "preprocessing_seconds": preprocessing_seconds, "checkpoint_reload_verification_seconds": reload_seconds,
        "evaluation_logging_seconds": writing_seconds,
        "amortized_inference_ms_per_origin": 1000 * inference_seconds / T,
        "throughput_origins_per_second": T / inference_seconds,
        "peak_process_rss_bytes": peak_rss, "process_rss_before_inference_bytes": rss_before,
        "peak_cuda_allocated_bytes": cuda_peak_allocated, "peak_cuda_reserved_bytes": cuda_peak_reserved,
        "evaluation_input_array_bytes": sequence.nbytes, "evaluation_prediction_array_bytes": prediction.nbytes,
        "resource_cost": None, "total_objective": None, "peak_algorithm_payload_bytes": None,
        "total_operation_units": None,
        "cost_caveat": "No calibrated common complete-cost kernel for upstream architectures: resource objective is unavailable, not zero. Parameter/buffer bytes omit activations and runtime overhead. RSS includes offline evaluation arrays/interpreter; CUDA peaks include model and inference allocations.",
        "timing_definition": "First held-out batched inference pass including host/device transfers and output copy, synchronized on CUDA; excludes source/checkpoint initialization, preprocessing, second reload verification and artifact writing. Amortized throughput is not single-origin online latency.",
        "baseline_reference": "No ReMemTree ridge reference exists in this checkpoint; persistence is provided separately.",
    })
    if payload.get('selection_metric')=='validation_minimax_mse_mae':
        # Validation provenance is not a score recomputed or selected on test.
        metrics['checkpoint_selection']={
            'metric':payload['selection_metric'],'normalizers':payload['selection_normalizers'],
            'validation_mse':payload['val_standardized_mse'],
            'validation_mae':payload['val_standardized_mae'],
            'score':payload['best_val_selection_score'],'best_step':best_step,
        }
    metrics["evaluation_artifact_bytes_before_metrics"] = sum(path.stat().st_size for path in output.iterdir() if path.is_file())
    save_json(output / "metrics.json", metrics)
    print(json.dumps({"dataset": cfg["dataset"], "model": name, "split": split_name,
                      "mse": metrics["mse"], "model_mse": metrics["model_mse"],
                      "inference_seconds": inference_seconds, "reload_identical": True}), flush=True)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--overrides", default="{}", help="JSON runtime overrides only; cannot change trained task")
    args = parser.parse_args()
    evaluate_baseline(args.checkpoint, args.output, args.split, json.loads(args.overrides))


if __name__ == "__main__":
    main()

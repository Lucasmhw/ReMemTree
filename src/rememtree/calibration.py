"""Validation-only, fixed directional deployment calibration.

The child is NOT a newly trained network. It retains every parent tensor and
adds one post-tanh gain per fixed Haar direction. Only the first seed fits gains;
other seeds must transfer a verified source vector without refitting or a
validation-dependent fallback. The finite SLSQP run is not an optimality proof.
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import time

import numpy as np
import scipy
from scipy.optimize import minimize
import torch

from .data import Scaler, load_dataset
from .model import ModelConfig, ReMemTree
from .train import dense_predict, require_observed_heldout
from .utils import save_json, sha256

ALGORITHM_ID = "fixed_haar_direction_gain_slsqp_two_start_quantized_v1"
GLOBAL_GRID = (0., .25, .5, .75, 1.)
SOLVER_OPTIONS = {"maxiter": 300, "ftol": 1e-10, "disp": False}
Q_TOLERANCE = 1e-8  # ONLY the epigraph residual; never relax either metric.


def _json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _finite_json(value):
    if isinstance(value, np.ndarray):
        return _finite_json(value.tolist())
    if isinstance(value, dict):
        return {str(k): _finite_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite_json(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


def _metrics(pred, truth):
    residual = pred - truth
    return {"mse": float(np.mean(residual ** 2)), "mae": float(np.mean(np.abs(residual)))}


def _load_payload(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def _load_model(payload):
    # Do not advance the caller's RNG merely by loading a checkpoint.
    state = payload["state_dict"]
    dtype = state["base_weight"].dtype
    if dtype not in (torch.float32, torch.float64):
        raise ValueError("Calibration supports float32 or float64 checkpoints")
    if any(t.is_floating_point() and t.dtype != dtype for t in state.values()):
        raise ValueError("Mixed floating checkpoint dtypes are unsupported")
    with torch.random.fork_rng(devices=[]):
        model = ReMemTree(ModelConfig(**payload["model_config"])).to(dtype=dtype)
    model.load_state_dict(state, strict=True)
    for name, value in model.state_dict().items():
        if value.dtype != state[name].dtype or not torch.equal(value, state[name]):
            raise ValueError(f"Checkpoint tensor changed on load: {name}")
    return model.eval()


def _validation(payload):
    cfg = payload["training_config"]
    saved = payload["data_manifest"]
    scaler = Scaler.from_dict(saved["scaler"])
    segments, scaler, actual = load_dataset(
        cfg["dataset"], cfg.get("data_root", "data"), cfg.get("lookback", 32),
        cfg.get("horizon", 4), cfg.get("clip", 3.), cfg.get("max_channels"),
        cfg.get("split", "ratio"), scaler)
    # The common loader materializes chronological segments. Only validation
    # is accessed/predicted here; no test metric or prediction is computed.
    val = segments["val"]
    del segments
    for key in ("dataset", "sha256", "columns", "p", "split", "boundaries",
                "lookback", "horizon", "max_channels", "scaler"):
        if saved.get(key) != actual.get(key):
            raise ValueError(f"Checkpoint data provenance mismatch: {key}")
    require_observed_heldout(val)
    if val.y.shape[1] != payload["model_config"]["p"]:
        raise ValueError("Checkpoint/data channel mismatch")
    return val, scaler


def _identity(payload):
    """Same arm except seed/execution location; no tolerance for new training."""
    config = copy.deepcopy(payload["training_config"])
    for field in ("seed", "device", "data_root"):
        config.pop(field, None)
    model = ModelConfig(**payload["model_config"]).to_dict()
    model.pop("readout_gain_mode")
    manifest = payload["data_manifest"]
    return {"training_config_without_seed_location": config, "model_config": model,
            "data": {k: manifest.get(k) for k in
                     ("dataset", "sha256", "columns", "p", "boundaries", "split", "scaler",
                      "lookback", "horizon", "max_channels")}}


def _components(model, val):
    frozen = model.export_numpy()
    x = val.inputs()[:val.n_origins]
    features, base = frozen.encode(x), frozen.base(x)
    state = np.zeros((frozen.tree.N, frozen.cfg.state_dim))
    coeff = np.empty((len(x), frozen.tree.N))
    for i, feature in enumerate(features):
        state = frozen.update(state, feature)
        coeff[i] = frozen.readout(state, feature)
    return frozen, base, coeff


def _prediction(tree, base, coefficients, gains):
    # Match deployment's arithmetic: scale AFTER adding the model-scale base.
    return (base + tree.reconstruct(coefficients * gains)) * math.sqrt(tree.p)


def _fit_gains(tree, base, coefficients, truth, dtype):
    """Exactly two declared starts, even if a start fails; quantize then guard."""
    started = time.perf_counter()
    n_nodes = tree.N
    ones = np.ones(n_nodes)
    normal = _metrics(_prediction(tree, base, coefficients, ones), truth)
    if not all(math.isfinite(v) and v > 0 for v in normal.values()):
        raise ValueError("Positive finite full MSE and MAE are required for minimax calibration")

    def actual(g):
        result = _metrics(_prediction(tree, base, coefficients, g), truth)
        result["score"] = max(result[k] / normal[k] for k in ("mse", "mae"))
        result["nonworse"] = all(result[k] <= normal[k] for k in ("mse", "mae"))
        return result

    global_candidates = [{"gain": gain, **actual(np.full(n_nodes, gain))} for gain in GLOBAL_GRID]
    global_winner = min((a for a in global_candidates if a["nonworse"]),
                        key=lambda a: (a["score"], -a["gain"]))
    # Offline-only dense design. Production retains its O(p) Haar transform.
    directions = tree.directions
    matrix = (coefficients[:, None, :] * directions.T[None, :, :] * math.sqrt(tree.p)).reshape(-1, n_nodes)
    residual = (base * math.sqrt(tree.p) - truth).ravel()
    count = len(residual)
    cache, work = {}, {"metric_gradient_evaluations": 0}

    def evaluate(z):
        g = z[:-1]
        if "g" not in cache or not np.array_equal(cache["g"], g):
            error = residual + matrix @ g
            values = np.array([np.mean(error ** 2) / normal["mse"],
                               np.mean(np.abs(error)) / normal["mae"]])
            jacobian = np.stack((2 * (matrix.T @ error) / (count * normal["mse"]),
                                 (matrix.T @ np.sign(error)) / (count * normal["mae"])))
            cache.update(g=g.copy(), values=values, jacobian=jacobian)
            work["metric_gradient_evaluations"] += 1
        return cache["values"], cache["jacobian"]

    starts = [np.ones(n_nodes + 1), np.r_[np.full(n_nodes, global_winner["gain"]), global_winner["score"]]]
    fallback = {"start_index": -1, "gains": ones.tolist(), "score": 1., "distance_to_full": 0.,
                "metrics": normal, "eligible": True, "source": "original_full_fallback"}
    eligible, candidates = [fallback], []
    for index, initial in enumerate(starts):
        tick = time.perf_counter()
        try:
            solved = minimize(lambda z: z[-1], initial,
                jac=lambda z: np.r_[np.zeros(n_nodes), 1.], method="SLSQP",
                bounds=[(0., 1.)] * (n_nodes + 1),
                constraints=[{"type": "ineq", "fun": lambda z: z[-1] - evaluate(z)[0],
                              "jac": lambda z: np.column_stack((-evaluate(z)[1], np.ones(2)))}],
                options=dict(SOLVER_OPTIONS))
            z = np.asarray(solved.x, dtype=np.float64)
            shape_ok = z.shape == (n_nodes + 1,)
            finite = bool(shape_ok and np.isfinite(z).all())
            box = bool(finite and (z >= 0).all() and (z <= 1).all())
            g = (torch.as_tensor(z[:-1], dtype=dtype).double().numpy() if finite else ones.copy())
            scored = actual(g) if finite else {"mse": None, "mae": None, "score": None, "nonworse": False}
            violation = max(0., scored["score"] - z[-1]) if finite else None
            accepted = bool(solved.success and box and scored["nonworse"] and violation <= Q_TOLERANCE)
            candidate = {"start_index": index, "initial": initial.tolist(), "raw_solution": z.tolist(),
                         "gains": g.tolist(), "q": float(z[-1]) if shape_ok else None,
                         "score": scored["score"], "metrics": {k: scored[k] for k in ("mse", "mae")},
                         "distance_to_full": float(np.sum((g - 1) ** 2)), "eligible": accepted,
                         "solver_success": bool(solved.success), "solver_status": int(solved.status),
                         "solver_message": str(solved.message), "iterations": int(solved.nit),
                         "function_evaluations": int(solved.nfev), "gradient_evaluations": int(solved.njev),
                         "finite": finite, "box_exact": box, "both_metrics_exact_nonworse": scored["nonworse"],
                         "q_constraint_violation": violation, "source": "SLSQP"}
        except (ValueError, FloatingPointError, RuntimeError) as exc:
            candidate = {"start_index": index, "initial": initial.tolist(), "eligible": False,
                         "solver_success": False, "solver_message": f"{type(exc).__name__}: {exc}", "source": "SLSQP"}
        candidate["elapsed_seconds"] = time.perf_counter() - tick
        candidates.append(_finite_json(candidate))
        if candidate["eligible"]:
            eligible.append(candidate)
    selected = min(eligible, key=lambda a: (a["score"], a["distance_to_full"], a["start_index"]))
    return np.asarray(selected["gains"]), {
        "solver_candidates": candidates, "global_candidates": global_candidates,
        "global_winner": global_winner, "full_metrics": normal, "selected": selected,
        "guard": {"exact_mse_and_mae_nonworse_after_dtype_quantization": True,
                  "saved_dtype": str(dtype), "q_tolerance_only": Q_TOLERANCE,
                  "used_full_fallback": selected["start_index"] == -1},
        "calibration_cost": {"solver_calls": 2, **work, "design_array_bytes": matrix.nbytes,
            "design_construction_multiplications": 2 * matrix.size,
            "metric_gradient_arithmetic_units": work["metric_gradient_evaluations"] * (6 * matrix.size + 10 * count + 4 * n_nodes),
            "solver_internal_arithmetic_units": None,
            "cost_scope": "Declared array arithmetic proxy; includes no claim of measured FLOPs or total process RAM. SLSQP internal work is unpriced and separately identified.",
            "elapsed_seconds": time.perf_counter() - started}}


def _unchanged_parent(parent, child):
    if child["training_config"] != parent["training_config"] or child["data_manifest"] != parent["data_manifest"]:
        raise ValueError("Child changed parent training configuration or data manifest")
    original = ModelConfig(**parent["model_config"]).to_dict()
    derived = ModelConfig(**child["model_config"]).to_dict()
    if original.pop("readout_gain_mode") != "none" or derived.pop("readout_gain_mode") != "directional" or original != derived:
        raise ValueError("Child must only add the directional gain mode")
    if set(child["state_dict"]) != set(parent["state_dict"]) | {"readout_gain"}:
        raise ValueError("Child state keys do not equal parent keys plus readout_gain")
    for name, value in parent["state_dict"].items():
        other = child["state_dict"][name]
        if value.dtype != other.dtype or value.shape != other.shape or not torch.equal(value, other):
            raise ValueError(f"Child changed a parent tensor: {name}")


def _verify_fit_record(record, tree, base, coefficients, truth, dtype):
    """Recheck selection and dtype guards from recorded solver outputs only."""
    full = _metrics(_prediction(tree, base, coefficients, np.ones(tree.N)), truth)
    if (record.get("solver_options") != SOLVER_OPTIONS or record.get("global_grid") != list(GLOBAL_GRID)
            or record.get("full_metrics") != full or len(record["solver_candidates"]) != 2):
        raise ValueError("Fitted calibration protocol differs from the declared algorithm")
    if not all(value > 0 and math.isfinite(value) for value in full.values()):
        raise ValueError("Invalid calibration normalizers")

    def score(g):
        values = _metrics(_prediction(tree, base, coefficients, g), truth)
        return values, max(values[k] / full[k] for k in ("mse", "mae"))

    grids = []
    for gain in GLOBAL_GRID:
        values, value = score(np.full(tree.N, gain))
        grids.append({"gain": gain, **values, "score": value,
                      "nonworse": all(values[k] <= full[k] for k in full)})
    global_winner = min((r for r in grids if r["nonworse"]), key=lambda r: (r["score"], -r["gain"]))
    if record.get("global_candidates") != grids or record.get("global_winner") != global_winner:
        raise ValueError("Global initialization grid record differs from saved arrays")
    starts = [np.ones(tree.N + 1), np.r_[np.full(tree.N, global_winner["gain"]), global_winner["score"]]]
    eligible = [{"start_index": -1, "gains": np.ones(tree.N).tolist(), "score": 1., "distance_to_full": 0.,
                 "metrics": full, "eligible": True, "source": "original_full_fallback"}]
    for index, candidate in enumerate(record["solver_candidates"]):
        if candidate["start_index"] != index or candidate["initial"] != starts[index].tolist():
            raise ValueError("Calibration starts differ from the fixed two-start protocol")
        if "raw_solution" not in candidate:
            if candidate["eligible"] or candidate["solver_success"]:
                raise ValueError("Solver exception cannot supply an eligible candidate")
            continue
        raw = np.asarray(candidate["raw_solution"], dtype=np.float64)
        finite = bool(raw.shape == (tree.N + 1,) and np.isfinite(raw).all())
        box = bool(finite and np.all(raw >= 0) and np.all(raw <= 1))
        g = torch.as_tensor(raw[:-1], dtype=dtype).double().numpy() if finite else np.ones(tree.N)
        if candidate["gains"] != g.tolist() or candidate["finite"] != finite or candidate["box_exact"] != box:
            raise ValueError("Saved candidate dtype/box guard differs from the raw solver output")
        valid = False
        if finite:
            values, value = score(g)
            violation = max(0., value - raw[-1])
            nonworse = all(values[k] <= full[k] for k in full)
            valid = bool(candidate["solver_success"] and box and nonworse and violation <= Q_TOLERANCE)
            if (candidate["metrics"] != values or candidate["score"] != value
                    or candidate["q"] != raw[-1] or candidate["q_constraint_violation"] != violation
                    or candidate["both_metrics_exact_nonworse"] != nonworse
                    or candidate["distance_to_full"] != float(np.sum((g - 1) ** 2))):
                raise ValueError("Saved solver candidate metrics/guard differ from arrays")
        if candidate["eligible"] != valid:
            raise ValueError("Invalid solver-success/strict-metric eligibility")
        if valid:
            eligible.append(candidate)
    selected = min(eligible, key=lambda a: (a["score"], a["distance_to_full"], a["start_index"]))
    if (record["selected"] != selected or record["gains"] != selected["gains"]
            or record["guard"] != {"exact_mse_and_mae_nonworse_after_dtype_quantization": True,
                "saved_dtype": str(dtype), "q_tolerance_only": Q_TOLERANCE,
                "used_full_fallback": selected["start_index"] == -1}):
        raise ValueError("Saved gain selection differs from the declared tie/fallback rule")


def _source(gain_source, parent, gains, seen=None):
    if gain_source is None:
        raise ValueError("fixed_gains requires a verified first-seed gain_source")
    if isinstance(gain_source, dict):
        path = Path(gain_source["path"]).resolve()
        if sha256(path) != gain_source["sha256"]:
            raise ValueError("Gain-source hash mismatch")
    else:
        path = Path(gain_source).resolve()
    if path.name != "calibration.json" or not path.is_file():
        raise ValueError("gain_source must name a calibration.json artifact")
    record = _verify(path.parent, set() if seen is None else seen)
    if record["fitted"] is not True or record["gain_source"] is not None:
        raise ValueError("Only a directly fitted first-seed artifact can supply gains")
    if record["arm_identity"] != _identity(parent):
        raise ValueError("Gain source and parent are from different training/data arms")
    expected = np.asarray(record["gains"], dtype=np.float64)
    if not np.array_equal(expected, gains):
        raise ValueError("Transferred gains differ from the verified source vector")
    return {"path": str(path), "sha256": sha256(path),
            "parent_checkpoint_sha256": record["parent_checkpoint_sha256"],
            "checkpoint_sha256": record["checkpoint_sha256"]}


def calibrate_checkpoint(parent, output, *, fixed_gains=None, gain_source=None) -> Path:
    """Derive a new child checkpoint; parent and every training artifact stay intact."""
    parent, output = Path(parent).resolve(), Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite calibration output: {output}")
    if fixed_gains is None and gain_source is not None:
        raise ValueError("A fitted first-seed calibration cannot declare a gain source")
    started = time.perf_counter()
    parent_hash = sha256(parent)
    payload = _load_payload(parent)
    if ModelConfig(**payload["model_config"]).readout_gain_mode != "none" or "deployment_calibration" in payload:
        raise ValueError("Parent must be an uncalibrated trained checkpoint")
    model = _load_model(payload)
    val, scaler = _validation(payload)
    frozen, base, coefficients = _components(model, val)
    truth = (val.raw[val.horizon:] - scaler.mean) / scaler.std
    dtype = payload["state_dict"]["base_weight"].dtype
    fitted = fixed_gains is None
    source = None
    if fitted:
        gains, fit = _fit_gains(frozen.tree, base, coefficients, truth, dtype)
    else:
        original = np.asarray(fixed_gains, dtype=np.float64)
        gains = torch.as_tensor(original, dtype=dtype).double().numpy()
        if (gains.shape != (frozen.tree.N,) or not np.isfinite(gains).all()
                or np.any(gains < 0) or np.any(gains > 1) or not np.array_equal(original, gains)):
            raise ValueError("Transferred gains must be exact saved-dtype values in [0,1]^N")
        source = _source(gain_source, payload, gains)
        fit = {"solver_candidates": [], "guard": {"transfer_without_refit_or_validation_fallback": True},
               "calibration_cost": {"solver_calls": 0, "design_array_bytes": 0}}
    child = copy.deepcopy(payload)
    child["model_config"] = {**payload["model_config"], "readout_gain_mode": "directional"}
    child["state_dict"]["readout_gain"] = torch.as_tensor(gains, dtype=dtype).clone()
    _unchanged_parent(payload, child)
    derived_model = _load_model(child)
    # These are validation predictions in the actual deployed arithmetic.
    model_prediction = dense_predict(derived_model, val)
    pred = model_prediction * math.sqrt(frozen.cfg.p)
    expected = _prediction(frozen.tree, base, coefficients, gains)
    if not np.array_equal(pred, expected):
        raise AssertionError("Calibration design and actual deployment prediction disagree")
    scores = _metrics(pred, truth)
    full = _metrics(_prediction(frozen.tree, base, coefficients, np.ones(frozen.tree.N)), truth)
    if fitted and not all(scores[k] <= full[k] for k in ("mse", "mae")):
        raise AssertionError("Quantized fitted gains failed exact deployment nonworse guard")
    output.mkdir(parents=True, exist_ok=True)
    origins = np.arange(val.global_start, val.global_start + val.n_origins)
    np.savez_compressed(output / "validation_predictions.npz", y_pred=pred, y_true=truth,
        model_y_pred=model_prediction, raw_y_true=val.raw[val.horizon:], origin=origins,
        target_index=origins + val.horizon, target_date=val.dates[val.horizon:].astype(str),
        parent_base_model=base, parent_coefficients_model=coefficients)
    prediction_hash = sha256(output / "validation_predictions.npz")
    binding = {"algorithm_id": ALGORITHM_ID, "fitted": fitted, "gains": gains.tolist(),
               "parent_checkpoint_path": str(parent), "parent_checkpoint_sha256": parent_hash,
               "gain_source": source, "predictions_sha256": prediction_hash,
               "source_sha256": sha256(__file__), "learned_weights_unchanged": True,
               "optimizer_training_performed": False, "selection_split": "val"}
    child["deployment_calibration"] = binding
    checkpoint = output / "checkpoint.pt"
    torch.save(child, checkpoint)
    reloaded1, reloaded2 = _load_model(_load_payload(checkpoint)), _load_model(_load_payload(checkpoint))
    first, second = dense_predict(reloaded1, val), dense_predict(reloaded2, val)
    if not np.array_equal(first, second) or not np.array_equal(first, model_prediction):
        raise AssertionError("Independent validation reloads are not identical")
    child_hash = sha256(checkpoint)
    save_json(output / "reload_check.json", {"passed": True, "max_abs_diff": 0., "rtol": 0, "atol": 0,
        "checkpoint_sha256": child_hash, "predictions_sha256": prediction_hash,
        "verified_on": "validation", "predictions_checked": val.n_origins,
        "independent_checkpoint_loads": 2})
    fit["calibration_cost"].update(total_elapsed_seconds=time.perf_counter() - started,
        parent_dense_validation_passes=1, child_dense_validation_passes=3,
        artifact_bytes_before_record=sum(p.stat().st_size for p in output.iterdir()))
    record = {"format_version": 1, **binding, "checkpoint_sha256": child_hash,
              "reload_sha256": sha256(output / "reload_check.json"), "validation_mse": scores["mse"],
              "validation_mae": scores["mae"], "full_validation_mse": full["mse"],
              "full_validation_mae": full["mae"], "validation_vectors": val.n_origins,
              "arm_identity": _identity(payload), "scipy_version": scipy.__version__,
              "solver_options": SOLVER_OPTIONS, "global_grid": GLOBAL_GRID,
              "optimality_claim": "Finite numerical candidates only; no exact/global solver certificate.", **fit}
    save_json(output / "calibration.json", _finite_json(record))
    if sha256(parent) != parent_hash:
        raise AssertionError("Parent checkpoint changed during calibration")
    verify_calibration_artifact(output)
    return checkpoint


def _verify(folder, seen):
    folder = Path(folder).resolve()
    if folder in seen:
        raise ValueError("Cyclic calibration provenance")
    seen = seen | {folder}
    record = _json(folder / "calibration.json")
    if record["format_version"] != 1 or record["algorithm_id"] != ALGORITHM_ID:
        raise ValueError("Unsupported calibration artifact")
    for filename, field in (("checkpoint.pt", "checkpoint_sha256"),
                            ("validation_predictions.npz", "predictions_sha256"),
                            ("reload_check.json", "reload_sha256")):
        if sha256(folder / filename) != record[field]:
            raise ValueError(f"Calibration artifact hash mismatch: {filename}")
    parent_path = Path(record["parent_checkpoint_path"])
    if sha256(parent_path) != record["parent_checkpoint_sha256"]:
        raise ValueError("Parent checkpoint hash mismatch")
    parent, child = _load_payload(parent_path), _load_payload(folder / "checkpoint.pt")
    _unchanged_parent(parent, child)
    binding = child["deployment_calibration"]
    if any(record.get(key) != value for key, value in binding.items()):
        raise ValueError("Calibration record/child metadata mismatch")
    if binding.get("optimizer_training_performed") is not False or binding.get("selection_split") != "val":
        raise ValueError("Invalid deployment provenance")
    gain_tensor = child["state_dict"]["readout_gain"]
    gains = gain_tensor.double().numpy()
    if (gains.shape != (len(parent["state_dict"]["node_ids"]),) or not np.isfinite(gains).all()
            or np.any(gains < 0) or np.any(gains > 1) or record["gains"] != gains.tolist()
            or gain_tensor.dtype != parent["state_dict"]["base_weight"].dtype):
        raise ValueError("Invalid saved direction gains")
    if record["arm_identity"] != _identity(parent):
        raise ValueError("Calibration arm identity changed")
    if record["fitted"] is True:
        if record["gain_source"] is not None or record["calibration_cost"]["solver_calls"] != 2:
            raise ValueError("Invalid fitted calibration provenance")
    elif record["fitted"] is False:
        checked = _source(record["gain_source"], parent, gains, seen)
        if checked != record["gain_source"] or record["calibration_cost"]["solver_calls"] != 0:
            raise ValueError("Invalid transferred calibration provenance")
    else:
        raise ValueError("fitted must be a boolean")
    val, scaler = _validation(parent)
    with np.load(folder / "validation_predictions.npz", allow_pickle=False) as saved:
        arrays = {name: saved[name] for name in saved.files}
    truth = (val.raw[val.horizon:] - scaler.mean) / scaler.std
    origins = np.arange(val.global_start, val.global_start + val.n_origins)
    expected = {"y_true": truth, "raw_y_true": val.raw[val.horizon:], "origin": origins,
                "target_index": origins + val.horizon, "target_date": val.dates[val.horizon:].astype(str)}
    if any(key not in arrays or not np.array_equal(arrays[key], value) for key, value in expected.items()):
        raise ValueError("Saved validation labels/origins differ from source CSV")
    pred, model_pred = arrays["y_pred"], arrays["model_y_pred"]
    p = parent["model_config"]["p"]
    if pred.shape != truth.shape or not np.isfinite(pred).all() or not np.array_equal(pred, model_pred * math.sqrt(p)):
        raise ValueError("Invalid validation prediction arrays")
    # Pure array verification; never forward a model or rerun the optimizer.
    from .tree import make_tree
    tree = make_tree(p, parent["model_config"].get("basis", "contrast"))
    base, coeff = arrays["parent_base_model"], arrays["parent_coefficients_model"]
    if base.shape != truth.shape or coeff.shape != (len(truth), tree.N) or not np.isfinite(base).all() or not np.isfinite(coeff).all():
        raise ValueError("Invalid saved parent decomposition")
    if not np.array_equal(pred, _prediction(tree, base, coeff, gains)):
        raise ValueError("Saved predictions do not equal the calibrated decomposition")
    scores = _metrics(pred, truth)
    full = _metrics(_prediction(tree, base, coeff, np.ones(tree.N)), truth)
    if record["fitted"]:
        _verify_fit_record(record, tree, base, coeff, truth, gain_tensor.dtype)
    elif (record.get("solver_candidates") != []
            or record.get("guard") != {"transfer_without_refit_or_validation_fallback": True}):
        raise ValueError("Transferred gain artifact must not refit or choose a fallback")
    for metric in ("mse", "mae"):
        if record[f"validation_{metric}"] != scores[metric] or record[f"full_validation_{metric}"] != full[metric]:
            raise ValueError("Saved calibration metrics differ from arrays")
        if record["fitted"] and scores[metric] > full[metric]:
            raise ValueError("Fitted gains violate strict dual-metric nonworse guard")
    reload = _json(folder / "reload_check.json")
    if (reload.get("passed") is not True or reload.get("max_abs_diff") != 0
            or reload.get("rtol") != 0 or reload.get("atol") != 0
            or reload.get("checkpoint_sha256") != record["checkpoint_sha256"]
            or reload.get("predictions_sha256") != record["predictions_sha256"]
            or reload.get("verified_on") != "validation"
            or reload.get("independent_checkpoint_loads") != 2
            or reload.get("predictions_checked") != len(truth) or record["validation_vectors"] != len(truth)):
        raise ValueError("Invalid validation reload evidence")
    return record


def verify_calibration_artifact(folder) -> dict:
    """Read-only hashes, parent identity, arrays, source labels and gain provenance.

    This checks recorded reload evidence; it does not claim to repeat inference.
    It never calls model forward, dense_predict, or an optimization routine.
    """
    return _verify(folder, set())

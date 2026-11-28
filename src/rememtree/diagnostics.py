"""Offline numerical checks on a trained checkpoint and an actual input stream.

These checks are supplementary evidence, not a proof or floating-point
certificate. Full-history shadow states and counterfactual suffixes are computed
ONLY here, never in the production executor. This diagnostic cost is reported
separately and is excluded from production resource comparisons.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import time

import numpy as np

from .data import Scaler, Segment, load_dataset
from .train import checkpoint_load, require_observed_heldout
from .tree import replay_lengths
from .utils import save_json, sha256


def _write_rows(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError("Diagnostics cannot write an empty evidence table")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _comparison_summary(rows: list[dict], error_name: str, bound_name: str,
                        tolerance: float) -> dict:
    error = np.asarray([row[error_name] for row in rows], dtype=np.float64)
    bound = np.asarray([row[bound_name] for row in rows], dtype=np.float64)
    positive = bound > 0
    return {"max_error": float(error.max(initial=0)),
            "max_bound": float(bound.max(initial=0)),
            "max_ratio_positive_bounds": float(np.max(error[positive] / bound[positive])) if positive.any() else None,
            "violations": int(np.count_nonzero(error > bound + tolerance)),
            "zero_bound_violations": int(np.count_nonzero((bound == 0) & (error > tolerance))),
            "max_excess_over_bound": float(np.maximum(error - bound, 0).max(initial=0))}


def generate_theory_checks(checkpoint, segment: Segment, output_dir,
                           sample_origins: int = 12) -> dict:
    """Compare real-stream full states against zero-anchor suffix reconstruction.

    Each theory_checks row changes only ONE node coefficient while all other
    coefficients equal the full-history values. Orthogonality makes the change
    of total squared error equal the change of that directional squared error.
    Both correction vectors remain inside r_c, so 4*(r_y+r_b)*coefficient_bound
    is a valid (usually loose) loss-difference bound for this comparison.

    Input ``segment`` must use the same frozen preprocessing as the checkpoint.
    The caller supplies the actual evaluation segment; no datasets are generated
    or substituted by this function. Samples are evenly spaced by time, not
    selected for favorable errors. Forecast targets must all be genuinely
    observed: input-only filling cannot serve as truth in loss diagnostics.
    Missing flags before the first target row do not invalidate state checks.
    """
    if isinstance(sample_origins, bool) or int(sample_origins) != sample_origins or sample_origins < 1:
        raise ValueError("sample_origins must be a positive integer")
    require_observed_heldout(segment)
    start_time = time.perf_counter()
    checkpoint, output_dir = Path(checkpoint), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model, payload = checkpoint_load(checkpoint)
    frozen = model.export_numpy()
    del model  # No need for both trainable and deployment parameter payloads.
    cfg, tree = frozen.cfg, frozen.tree
    if segment.y.ndim != 2 or segment.y.shape[1] != cfg.p or segment.lookback != cfg.lookback:
        raise ValueError("Segment shape/lookback do not match the trained model")
    n_origins = segment.n_origins
    if n_origins < 1:
        raise ValueError("Segment has no labeled prediction origins")
    tolerance = 1e-10
    if not np.isfinite(segment.y).all() or np.max(np.linalg.norm(segment.y, axis=1)) > cfg.r_y + tolerance:
        raise ValueError("Diagnostics require bounded model-scale observations")
    manifest = payload.get("data_manifest", {})
    if "scaler" in manifest:
        expected = Scaler.from_dict(manifest["scaler"]).transform(segment.raw)
        if not np.allclose(segment.y, expected, rtol=0, atol=1e-12):
            raise ValueError("Segment preprocessing differs from checkpoint's frozen scaler")
    training_config = payload.get("training_config", {})
    max_window = int(training_config.get("W", training_config.get("max_replay", 32)))
    widths = replay_lengths(max_window)
    selected = set(np.unique(np.linspace(0, n_origins - 1,
                                         min(int(sample_origins), n_origins), dtype=int)).tolist())
    inputs = segment.inputs()[:n_origins]
    features = frozen.encode(inputs)
    full_state = np.zeros((tree.N, cfg.state_dim), dtype=np.float64)
    rows, contraction_rows = [], []
    replay_update_calls = contraction_update_calls = 0
    radius = cfg.r_y + cfg.r_b
    for origin, feature in enumerate(features):
        previous = full_state
        full_state = frozen.update(previous, feature)
        if origin not in selected:
            continue
        timestamp = origin + 1  # Executor times are one based; origin remains zero based.
        opposite = -previous
        alternate_next = frozen.update(opposite, feature)
        contraction_update_calls += tree.N
        before = np.linalg.norm(previous - opposite, axis=-1)
        after = np.linalg.norm(full_state - alternate_next, axis=-1)
        for node in range(tree.N):
            contraction_rows.append({"origin": origin, "t": timestamp, "node": node,
                                     "rho": float(frozen.rho[node]),
                                     "before_distance": float(before[node]),
                                     "after_distance": float(after[node]),
                                     "contraction_bound": float(frozen.rho[node] * before[node])})
        full_coefficients = frozen.readout(full_state, feature)
        base = frozen.base(inputs[origin])
        target = segment.y[origin + segment.horizon]
        if np.linalg.norm(base) > cfg.r_b + tolerance:
            raise AssertionError("Reference prediction violates its declared radius")
        projected_residual = tree.project(target - base)
        for width in widths:
            first = max(0, origin - width + 1)
            recovered = np.zeros_like(full_state)
            for historical_feature in features[first:origin + 1]:
                recovered = frozen.update(recovered, historical_feature)
                replay_update_calls += tree.N
            recovered_coefficients = frozen.readout(recovered, feature)
            state_error = np.linalg.norm(recovered - full_state, axis=-1)
            state_bound = (np.zeros(tree.N) if timestamp <= width else
                           frozen.state_radius * frozen.rho ** width)
            coefficient_error = np.abs(recovered_coefficients - full_coefficients)
            coefficient_bound = frozen.readout_lipschitz * state_bound
            # This is the EXACT total-SSE difference for replacing one component.
            # Do not interpret it as replacing every node at once.
            loss_difference = np.abs((recovered_coefficients - projected_residual) ** 2
                                     - (full_coefficients - projected_residual) ** 2)
            loss_bound = 4 * radius * coefficient_bound
            for node in range(tree.N):
                rows.append({"origin": origin, "t": timestamp, "node": node,
                             "w": width, "actual_replay_steps": timestamp - first,
                             "exact_prefix": timestamp <= width,
                             "rho": float(frozen.rho[node]),
                             "state_error": float(state_error[node]),
                             "state_bound": float(state_bound[node]),
                             "coefficient_error": float(coefficient_error[node]),
                             "coefficient_bound": float(coefficient_bound[node]),
                             "loss_difference": float(loss_difference[node]),
                             "loss_bound": float(loss_bound[node])})
    _write_rows(output_dir / "theory_checks.csv", rows)
    _write_rows(output_dir / "contraction_checks.csv", contraction_rows)
    # Dense basis is deliberately allocated here only, as an offline diagnostic.
    directions = tree.directions
    basis_summary = {
        "basis": cfg.basis, "predictor_name": cfg.model_name,
        "node_count": tree.N, "target_dimension": cfg.p,
        "orthogonality_max_abs_error": float(np.max(np.abs(directions @ directions.T - np.eye(tree.N)))),
        "zero_sum_applicable": not tree.has_mean_direction,
        "zero_sum_max_abs_error": (None if tree.has_mean_direction else
                                   float(np.max(np.abs(directions.sum(axis=1))))),
        "contrast_zero_sum_max_abs_error": float(np.max(np.abs(
            directions[int(tree.has_mean_direction):].sum(axis=1)))),
        "mean_direction_node": tree.mean_node,
        "mean_direction_max_abs_error": (float(np.max(np.abs(directions[0] - 1 / np.sqrt(cfg.p))))
                                         if tree.has_mean_direction else None),
        "reconstruction_target": "identity" if tree.has_mean_direction else "zero_mean_projection",
        "reconstruction_max_abs_error": float(np.max(np.abs(
            directions.T @ directions - (np.eye(cfg.p) if tree.has_mean_direction else
                                           np.eye(cfg.p) - np.ones((cfg.p,cfg.p))/cfg.p)))),
        "dense_basis_allocated_only_for_offline_check": True,
        "dense_basis_bytes": directions.nbytes,
    }
    save_json(output_dir / "basis_checks.json", basis_summary)
    summary = {
        "status": "finite_sample_numerical_checks_not_a_proof",
        "basis_type": cfg.basis, "predictor_name": cfg.model_name,
        "checkpoint_sha256": sha256(checkpoint),
        "dataset_sha256_from_checkpoint": manifest.get("sha256"),
        "segment": segment.name, "segment_global_start": segment.global_start,
        "sample_origins": sorted(selected), "selection_rule": "evenly_spaced_time_indices",
        "nodes_checked": list(range(tree.N)), "replay_lengths": list(widths),
        "tolerance_absolute": tolerance, "recovery_rows": len(rows),
        "state": _comparison_summary(rows, "state_error", "state_bound", tolerance),
        "coefficient": _comparison_summary(rows, "coefficient_error", "coefficient_bound", tolerance),
        "loss": _comparison_summary(rows, "loss_difference", "loss_bound", tolerance),
        "contraction": _comparison_summary(contraction_rows, "after_distance", "contraction_bound", tolerance),
        "basis": basis_summary,
        "loss_comparison": "absolute total SSE change replacing one node coefficient; all others full-history",
        "cost_excluded_from_production": True,
        "diagnostic_cost": {"full_history_update_calls": n_origins * tree.N,
                            "counterfactual_replay_update_calls": replay_update_calls,
                            "contraction_extra_update_calls": contraction_update_calls,
                            "inputs_bytes": inputs.nbytes, "features_bytes": features.nbytes,
                            "basis_bytes": directions.nbytes,
                            "wall_seconds": time.perf_counter() - start_time},
        "limitations": ["No interval arithmetic error certification",
                        "A finite set of successful checks does not establish a universal theorem",
                        "No counterfactual diagnostics are used to select test hyperparameters"],
    }
    save_json(output_dir / "diagnostics_summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--sample-origins", type=int, default=12)
    args = parser.parse_args()
    _, payload = checkpoint_load(args.checkpoint)
    config, info = payload["training_config"], payload["data_manifest"]
    segments, _, current_info = load_dataset(
        config["dataset"], args.data_root or config.get("data_root", "data"),
        info["lookback"], info["horizon"], info["scaler"]["clip"],
        info.get("max_channels"), info["split"], Scaler.from_dict(info["scaler"]))
    if current_info["sha256"] != info["sha256"]:
        raise ValueError("Dataset bytes differ from the checkpoint manifest")
    generate_theory_checks(args.checkpoint, segments[args.split], args.output, args.sample_origins)


if __name__ == "__main__":
    main()

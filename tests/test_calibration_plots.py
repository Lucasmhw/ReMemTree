"""Synthetic-only tests for complete, honest phase-four visualization/reporting."""
import copy
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rememtree.utils import save_json, sha256

SPEC = importlib.util.spec_from_file_location("phase4_plots", Path(__file__).resolve().parents[1]/"scripts/plot_calibration_study.py")
plots = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(plots)


def synthetic_bundle():
    rows, children, calibrations, arrays, jobs, records = [], [], {}, {}, [], []
    primary = {d: "refined" if i % 2 else "control" for i, d in enumerate(plots.DATASETS)}
    for i, dataset in enumerate(plots.DATASETS):
        p = 5 if dataset == "weather_clean" else 3
        truth = np.zeros((9, p))
        origins = np.arange(100, 109)
        for sidx, seed in enumerate(plots.SEEDS):
            methods = [("own", arm, variant) for arm in plots.ARMS for variant in
                       (("full", "calibrated", "base", "persistence_raw") if arm == "control" else ("full", "calibrated", "base"))]
            methods += [("baseline", None, model) for model in plots.BASELINES]
            for kind, arm, variant in methods:
                magnitude = ({"full": .65, "calibrated": .7, "base": .75, "persistence_raw": .9}[variant]
                             if kind == "own" else .5 + .1*plots.BASELINES.index(variant))
                if dataset == "etth2" and kind == "own" and variant == "calibrated": magnitude = .4
                magnitude += .01*sidx
                pred = np.broadcast_to((magnitude + np.linspace(-.02, .02, 9))[:, None], truth.shape).copy()
                key = (dataset, seed, kind, arm, variant)
                arrays[key] = {"y_true": truth, "y_pred": pred, "origin": origins, "target_index": origins+4,
                               "target_date": np.asarray([f"t{t}" for t in origins+4])}
                is_primary = kind == "own" and arm == primary[dataset] and variant == "calibrated"
                row = {"dataset": dataset, "seed": seed, "kind": kind, "arm": arm, "variant": variant,
                       "primary": is_primary, "model": f"{arm}/{variant}" if kind == "own" else variant,
                       "mse": float(np.mean(pred**2)), "mae": float(np.mean(abs(pred))), "n_origins": 9,
                       "total_operation_units": 200 if variant == "calibrated" else 190,
                       "peak_algorithm_payload_bytes": 1000 if variant == "calibrated" else 976,
                       "wall_seconds": .1, "peak_process_rss_bytes": 2000, "checkpoint_io_bytes": 3000,
                       "resource_cost": None, "checkpoint_sha256": "a"*64, "metrics_path": f"/{dataset}/{seed}/{arm}/{variant}/metrics.json"}
                rows.append(row)
                records.append({"kind": kind, "arm": arm, "variant": variant, "primary": is_primary,
                    "expected": {"dataset": dataset, "seed": seed, "model": row["model"]},
                    "path": row["metrics_path"], "checkpoint": "unused", "calibration_path": None, "data_manifest": {}})
            for arm in plots.ARMS:
                gain = np.linspace(.1, 1., p).astype(np.float32).astype(float).tolist()
                cal = {"gains": gain, "fitted": sidx == 0, "checkpoint_sha256": "a"*64,
                       "full_validation_mse": 2., "full_validation_mae": 1.2,
                       "validation_mse": 1.8 if sidx == 0 else 2.1, "validation_mae": 1. if sidx == 0 else 1.3,
                       "calibration_cost": {"solver_calls": 2 if sidx == 0 else 0,
                                            "total_elapsed_seconds": .2, "design_array_bytes": 100}}
                calibrations[(dataset, arm, seed)] = cal
                children.append({"dataset": dataset, "arm": arm, "seed": seed, "gains": gain,
                                 "checkpoint_sha256": "a"*64, "config": {"basis": "complete"}, "data_manifest": {"p": p}})
        for model in plots.BASELINES:
            for trial in range(4):
                jobs.append({"dataset": dataset, "model": model, "seed": plots.SEEDS[0], "trial": trial,
                    "learning_rate": [.0001, .0003, .001, .003][trial], "validation_mse": 1.+trial*.1,
                    "validation_mae": .5+trial*.1, "validation_selection_score": 1.+abs(trial-1)*.2, "best_step": 100})
    freeze = {"primary_selection": primary, "baseline_study": {"all_training_jobs": jobs},
              "expected_test_evaluations": records, "own_studies": [{"all_children": children}]}
    return {"freeze": freeze, "rows": pd.DataFrame(rows), "children": children,
            "calibrations": calibrations, "arrays": arrays, "inputs_sha256": {}}


def test_percentage_has_explicit_zero_guard_and_preserves_worsening():
    assert plots.percentage(2., 1.) == 50.
    assert plots.percentage(1., 2.) == -100.
    assert np.isnan(plots.percentage(0., 0.))
    assert np.isnan(plots.percentage(0., 1.))
    with pytest.raises(ValueError): plots.percentage(-1., 1.)
    with pytest.raises(ValueError): plots.percentage(1., float("nan"))


def test_temporal_difference_uses_all_rows_and_checks_labels_origins():
    bundle = synthetic_bundle()
    d, s = plots.DATASETS[0], plots.SEEDS[0]
    a = bundle["arrays"][(d, s, "own", "control", "calibrated")]
    b = bundle["arrays"][(d, s, "baseline", None, "DLinear")]
    result = plots.matched_difference(a, b)
    assert len(result["mse"]) == 9
    np.testing.assert_allclose(result["mse"][-1], np.sum(np.mean(a["y_pred"]**2-b["y_pred"]**2, axis=1)))
    for key in ("y_true", "origin", "target_index", "target_date"):
        bad = copy.deepcopy(b)
        if key == "target_date": bad[key][0] = "bad"
        else: bad[key].flat[0] += 1
        with pytest.raises(ValueError, match="unmatched"):
            plots.matched_difference(a, bad)


def test_inventory_rejects_missing_alias_and_duplicate_predictions():
    bundle = synthetic_bundle(); freeze = bundle["freeze"]
    records = freeze["expected_test_evaluations"]
    plots.exact_inventory(records, freeze["primary_selection"])
    with pytest.raises(ValueError): plots.exact_inventory(records[:-1], freeze["primary_selection"])
    duplicate = copy.deepcopy(records); duplicate[1] = duplicate[0]
    with pytest.raises(ValueError): plots.exact_inventory(duplicate, freeze["primary_selection"])
    wrong = copy.deepcopy(records); wrong[0]["primary"] = not wrong[0]["primary"]
    with pytest.raises(ValueError, match="Primary alias"):
        plots.exact_inventory(wrong, freeze["primary_selection"])


def test_tables_include_every_method_seed_arm_trial_and_negative_result():
    data = plots.tables(synthetic_bundle())
    assert len(data["seed_metrics"]) == 216
    assert len(data["all_method_summary"]) == 72
    assert len(data["primary_table"]) == 12
    assert len(data["own_contributions"]) == 144
    assert len(data["gain_transfer"]) == 72
    assert len(data["baseline_validation_trials"]) == 120
    assert len(data["cost_gain_stats"]) == 36
    assert len(data["temporal_loss_difference"]) == 6*3*2*9
    assert (data["primary_table"].improvement_percent < 0).any()
    assert (data["primary_table"].improvement_percent > 0).any()
    assert (data["gain_transfer"].this_seed_val_improvement_percent < 0).any()
    assert set(data["temporal_loss_difference"].baseline_posthoc_mean_mse) == {"DLinear"}
    assert not data["primary_table"].comparator_used_for_selection.any()


def test_render_all_six_types_and_preserve_existing_output(tmp_path):
    out = tmp_path/"figures"
    record = plots.render(synthetic_bundle(), out)
    assert len(list(out.glob("T*.png"))) == 6
    assert len(list(out.glob("T*.pdf"))) == 6
    assert len(list(out.glob("*.csv"))) == 9
    assert record["inference_performed"] is False and record["test_selection_performed"] is False
    assert record["primary_evaluations_reused"] == 18
    for name, digest in record["output_files_sha256"].items(): assert sha256(out/name) == digest
    explanation = (out/"interpretation.txt").read_text()
    assert "1/6 tasks" in explanation and "worsens on 5/6" in explanation
    assert "not independent data samples" in explanation
    assert not any("\u4e00" <= char <= "\u9fff" for char in explanation)
    with pytest.raises(ValueError, match="new or empty"):
        plots.render(synthetic_bundle(), out)


def sealed_synthetic(tmp_path, monkeypatch):
    bundle = synthetic_bundle(); freeze = bundle["freeze"]
    results = tmp_path/"results"; results.mkdir()
    audits = []
    frame_rows = list(bundle["rows"].itertuples())
    for i, (record, row) in enumerate(zip(freeze["expected_test_evaluations"], frame_rows, strict=True)):
        folder = results/"benchmark"/str(i); folder.mkdir(parents=True)
        path = folder/"metrics.json"; record["path"] = str(path)
        save_json(path, {"mse": row.mse, "mae": row.mae, "n_origins": 9,
                        "total_operation_units": row.total_operation_units,
                        "peak_algorithm_payload_bytes": row.peak_algorithm_payload_bytes})
        key = (row.dataset, row.seed, row.kind, record["arm"], row.variant)
        np.savez_compressed(folder/"predictions.npz", **bundle["arrays"][key])
        save_json(folder/"reload_check.json", {"passed": True})
        audits.append({"metrics_sha256": sha256(path), "predictions_sha256": sha256(folder/"predictions.npz"),
                       "reload_path": str(folder/"reload_check.json"), "reload_sha256": sha256(folder/"reload_check.json"),
                       "checkpoint_sha256": "a"*64, "source_targets_verified": True, "truth_sha256": row.dataset,
                       "origin_sha256": row.dataset, "predictions_checked": 9, "task_signature": {"lookback": 2, "p": 3}})
    evidence = {}
    for i, child in enumerate(bundle["children"]):
        folder = tmp_path/"calibrations"/str(i); folder.mkdir(parents=True)
        path = folder/"calibration.json"; child["calibration_path"] = str(path)
        save_json(path, bundle["calibrations"][(child["dataset"], child["arm"], child["seed"])])
        evidence[str(path)] = sha256(path)
    freeze["evidence_files_sha256"] = evidence
    save_json(results/"pretest_freeze.json", freeze)
    save_json(results/"artifact_verification.json", {"passed": True, "count": 216,
              "checked": audits, "heldout_predictions_checked": 216*9})
    complete = {"status": "complete", "evaluations": 216, "test_selection_or_retraining": False,
                "independent_confirmation": False, "primary_selection": freeze["primary_selection"],
                "pretest_freeze_sha256": sha256(results/"pretest_freeze.json"),
                "artifact_verification_sha256": sha256(results/"artifact_verification.json"), "summary_files_sha256": {}}
    save_json(results/"calibration_evaluation_complete.json", complete)
    audit_by_path = {r["path"]: a for r, a in zip(freeze["expected_test_evaluations"], audits, strict=True)}
    monkeypatch.setattr(plots.evaluation, "assert_frozen", lambda project, f: None)
    monkeypatch.setattr(plots.evaluation, "check_evaluation", lambda r: audit_by_path[r["path"]])
    return results


def test_readonly_completed_loader_binds_hashes_and_complete_identity(tmp_path, monkeypatch):
    results = sealed_synthetic(tmp_path, monkeypatch)
    before = {str(p): sha256(p) for p in results.rglob("*") if p.is_file()}
    bundle = plots.load_complete(results)
    assert len(bundle["rows"]) == 216 and len(bundle["calibrations"]) == 36
    assert before == {str(p): sha256(p) for p in results.rglob("*") if p.is_file()}
    with pytest.raises(ValueError, match="separate"):
        plots.run(results, results/"figures")
    path = results/"benchmark/0/metrics.json"
    path.write_text(path.read_text()+" ")
    with pytest.raises(ValueError, match="artifact changed"):
        plots.load_complete(results)


def test_incomplete_study_cannot_be_reported_or_plotted(tmp_path, monkeypatch):
    results = sealed_synthetic(tmp_path, monkeypatch)
    path = results/"calibration_evaluation_complete.json"
    record = json.loads(path.read_text()); record["evaluations"] = 215
    save_json(path, record)
    with pytest.raises(ValueError, match="Complete exploratory"):
        plots.load_complete(results)

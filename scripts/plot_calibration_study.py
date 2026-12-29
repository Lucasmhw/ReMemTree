"""Six predeclared phase-four figures from a complete, verified frozen study.

No training, inference, selection or repair occurs here. All six historical
tasks are development evidence. Every seed and negative result is retained.
Output must be a new or empty directory. Seed dispersion is descriptive only.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_calibration_evaluation as evaluation
from rememtree.tree import make_tree
from rememtree.utils import save_json, sha256

DATASETS, SEEDS, BASELINES = evaluation.DATASETS, evaluation.SEEDS, evaluation.BASELINES
ARMS = ("control", "refined")
NAMES = {"etth1": "ETTh1", "exchange_rate": "ExchangeRate", "illness": "ILI",
         "ecb_fx8": "ECB FX8", "weather_clean": "Weather clean", "etth2": "ETTh2"}
COLORS = ("#245B8A", "#C66B25", "#39805A", "#8B5BA7", "#C34C65", "#58727B")
FIGURES = {
    "T01": "Primary versus strongest baseline mean: MSE and MAE signed percentage improvement",
    "T02": "All paired seeds: calibrated memory versus parent full and same-parent reference",
    "T03": "First-seed validation fit versus fixed-gain validation/test transfer",
    "T04": "Fixed per-direction gains and Haar depth, both arms on every task",
    "T05": "All 120 first-seed baseline learning-rate trials on validation",
    "T06": "Complete chronological cumulative loss differences versus post-hoc mean-MSE baseline",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def percentage(comparator, candidate):
    """Positive means lower loss. A zero comparator has undefined percentage."""
    require(np.isfinite(comparator) and np.isfinite(candidate) and comparator >= 0 and candidate >= 0,
            "Losses must be finite and nonnegative")
    return np.nan if comparator == 0 else 100. * (comparator - candidate) / comparator


def matched_difference(left, right):
    for key in ("y_true", "origin", "target_index", "target_date"):
        require(np.array_equal(left[key], right[key]), "Temporal comparison has unmatched labels/origins: " + key)
    a, b, truth = left["y_pred"], right["y_pred"], left["y_true"]
    require(a.shape == b.shape == truth.shape and a.ndim == 2 and np.isfinite(a).all() and np.isfinite(b).all(),
            "Invalid temporal prediction arrays")
    # Negative cumulative difference means lower primary loss.
    return {"mse": np.cumsum(np.mean((a-truth)**2 - (b-truth)**2, axis=1)),
            "mae": np.cumsum(np.mean(np.abs(a-truth) - np.abs(b-truth), axis=1))}


def exact_inventory(records, primary):
    expected = {(d, s, "own", a, v) for d in DATASETS for s in SEEDS for a in ARMS
                for v in (("full", "calibrated", "base", "persistence_raw") if a == "control" else ("full", "calibrated", "base"))}
    expected |= {(d, s, "baseline", None, b) for d in DATASETS for s in SEEDS for b in BASELINES}
    actual = [(r["expected"]["dataset"], r["expected"]["seed"], r["kind"], r["arm"], r["variant"]) for r in records]
    require(len(actual) == 216 and len(set(actual)) == 216 and set(actual) == expected, "Exactly all 216 evaluation identities required")
    require(len({str(Path(r["path"]).resolve()) for r in records}) == 216, "Duplicate evaluation path")
    require(set(primary) == set(DATASETS), "Complete primary selection required")
    for r in records:
        expected_primary = r["kind"] == "own" and r["variant"] == "calibrated" and r["arm"] == primary[r["expected"]["dataset"]]
        require(r["primary"] is expected_primary, "Primary alias differs from the frozen first-seed arm")


def load_complete(results):
    results = Path(results).resolve()
    freeze = read(results / "pretest_freeze.json")
    complete = read(results / "calibration_evaluation_complete.json")
    sealed = read(results / "artifact_verification.json")
    project = Path(__file__).resolve().parents[1]
    evaluation.assert_frozen(project, freeze)
    require(complete["status"] == "complete" and complete["evaluations"] == 216
            and complete["test_selection_or_retraining"] is False and complete["independent_confirmation"] is False,
            "Complete exploratory evidence is required before plotting")
    require(complete["pretest_freeze_sha256"] == sha256(results / "pretest_freeze.json")
            and complete["artifact_verification_sha256"] == sha256(results / "artifact_verification.json"),
            "Completion/freeze verification hash mismatch")
    require(complete["primary_selection"] == freeze["primary_selection"], "Completion primary alias mismatch")
    require(sealed["passed"] is True and sealed["count"] == 216 and len(sealed["checked"]) == 216, "Incomplete sealed audit")
    inputs = dict(freeze["evidence_files_sha256"])
    inputs.update({str(results/name): sha256(results/name) for name in
                   ("pretest_freeze.json", "calibration_evaluation_complete.json", "artifact_verification.json")})
    for name, digest in complete["summary_files_sha256"].items():
        path = (results/name).resolve()
        require(path.is_relative_to(results) and sha256(path) == digest, "Frozen summary hash/path mismatch")
        inputs[str(path)] = digest
    records = freeze["expected_test_evaluations"]
    exact_inventory(records, freeze["primary_selection"])
    require({p.resolve() for p in results.rglob("metrics.json")} == {Path(r["path"]).resolve() for r in records},
            "Missing or extra test metrics")
    rows, arrays, identities = [], {}, {}
    for record, audit in zip(records, sealed["checked"], strict=True):
        actual = evaluation.check_evaluation(record)
        require(actual == audit and actual["source_targets_verified"], "Completed evaluation evidence changed")
        task = dict(actual["task_signature"])
        task.pop("lookback")  # Both retained arms may have different input lengths.
        task.update({k: actual[k] for k in ("truth_sha256", "origin_sha256", "predictions_checked")})
        dataset, seed = record["expected"]["dataset"], record["expected"]["seed"]
        identities.setdefault(dataset, task)
        require(identities[dataset] == task, "Cross-method task targets or scales differ")
        path = Path(record["path"])
        for p, digest in ((path, audit["metrics_sha256"]), (path.parent/"predictions.npz", audit["predictions_sha256"]),
                          (Path(audit["reload_path"]), audit["reload_sha256"])):
            require(sha256(p) == digest, "Checked artifact changed while reading")
            inputs[str(p.resolve())] = digest
        metric = read(path)
        row = {"dataset": dataset, "seed": seed, "kind": record["kind"], "arm": record["arm"],
               "variant": record["variant"], "primary": record["primary"], "model": record["expected"]["model"],
               "checkpoint_sha256": audit["checkpoint_sha256"], "metrics_path": str(path)}
        row.update({key: metric.get(key) for key in ("mse", "mae", "n_origins", "wall_seconds", "peak_process_rss_bytes",
            "peak_algorithm_payload_bytes", "total_operation_units", "resource_cost", "checkpoint_io_bytes")})
        require(all(np.isfinite(row[k]) and row[k] >= 0 for k in ("mse", "mae")), "Invalid reported loss")
        rows.append(row)
        with np.load(path.parent/"predictions.npz", allow_pickle=False) as data:
            arrays[(dataset, seed, record["kind"], record["arm"], record["variant"])] = {
                key: data[key] for key in ("y_pred", "y_true", "origin", "target_index", "target_date")}
    require(sum(a["predictions_checked"] for a in sealed["checked"]) == sealed["heldout_predictions_checked"],
            "Sealed total prediction coverage mismatch")
    children = [child for study in freeze["own_studies"] for child in study["all_children"]]
    require(len(children) == 36 and {(r["dataset"], r["arm"], r["seed"]) for r in children} ==
            {(d, a, s) for d in DATASETS for a in ARMS for s in SEEDS}, "Both arms/all seed calibrations required")
    calibrations = {}
    for child in children:
        path = Path(child["calibration_path"])
        digest = freeze["evidence_files_sha256"].get(str(path.resolve()))
        require(digest is not None and sha256(path) == digest, "Calibration metadata not bound by global freeze")
        inputs[str(path.resolve())] = digest
        record = read(path)
        require(record["checkpoint_sha256"] == child["checkpoint_sha256"] and record["gains"] == child["gains"],
                "Frozen gain metadata changed")
        calibrations[(child["dataset"], child["arm"], child["seed"])] = record
    return {"freeze": freeze, "rows": pd.DataFrame(rows), "arrays": arrays,
            "children": children, "calibrations": calibrations, "inputs_sha256": inputs,
            "pretest_freeze_sha256": sha256(results/"pretest_freeze.json")}


def tables(bundle):
    frame, freeze = bundle["rows"], bundle["freeze"]
    index = {(r.dataset, r.seed, r.kind, r.arm, r.variant): r for r in frame.itertuples()}
    summaries, primary_table, contributions, transfer, gains, cost_rows = [], [], [], [], [], []
    best_mse = {}
    for dataset in DATASETS:
        own = frame[(frame.dataset == dataset) & frame.primary]
        require(sorted(own.seed) == sorted(SEEDS), "Primary table requires every seed")
        for metric in ("mse", "mae"):
            own_mean = float(own[metric].mean())
            values = {}
            for method in ("Primary", *BASELINES):
                part = own if method == "Primary" else frame[(frame.dataset == dataset) & (frame.kind == "baseline") & (frame.variant == method)]
                require(sorted(part.seed) == sorted(SEEDS), "Missing seed in a reported model")
                values[method] = float(part[metric].mean())
                summaries.append({"dataset": dataset, "method": method, "metric": metric, "mean": values[method],
                                  "seed_sd_descriptive": float(part[metric].std(ddof=1)), "seed_count": 3})
            winner = min(BASELINES, key=lambda m: (values[m], BASELINES.index(m)))
            if metric == "mse": best_mse[dataset] = winner
            primary_table.append({"dataset": dataset, "primary_arm": freeze["primary_selection"][dataset], "metric": metric,
                "primary_mean": own_mean, "best_baseline_posthoc": winner, "best_baseline_mean": values[winner],
                "improvement_percent": percentage(values[winner], own_mean),
                "percentage_defined": values[winner] > 0, "comparator_used_for_selection": False})
        for arm in ARMS:
            first = bundle["calibrations"][(dataset, arm, SEEDS[0])]
            for seed in SEEDS:
                child = bundle["calibrations"][(dataset, arm, seed)]
                require(child["gains"] == first["gains"] and child["fitted"] is (seed == SEEDS[0]), "Gain transfer differs across seeds")
                calibrated = index[(dataset, seed, "own", arm, "calibrated")]
                parent = index[(dataset, seed, "own", arm, "full")]
                for metric in ("mse", "mae"):
                    for comparator in ("full", "base"):
                        ref = index[(dataset, seed, "own", arm, comparator)]
                        contributions.append({"dataset": dataset, "arm": arm, "seed": seed, "metric": metric,
                            "comparator": comparator, "primary_arm": arm == freeze["primary_selection"][dataset],
                            "comparator_loss": getattr(ref, metric), "calibrated_loss": getattr(calibrated, metric),
                            "improvement_percent": percentage(getattr(ref, metric), getattr(calibrated, metric))})
                    transfer.append({"dataset": dataset, "arm": arm, "seed": seed, "metric": metric,
                        "fitted_seed": seed == SEEDS[0],
                        "first_seed_val_improvement_percent": percentage(first[f"full_validation_{metric}"], first[f"validation_{metric}"]),
                        "this_seed_val_improvement_percent": percentage(child[f"full_validation_{metric}"], child[f"validation_{metric}"]),
                        "this_seed_test_improvement_percent": percentage(getattr(parent, metric), getattr(calibrated, metric))})
                g = np.asarray(child["gains"])
                cost_rows.append({"dataset": dataset, "arm": arm, "seed": seed, "primary": calibrated.primary,
                    "nodes": len(g), "gain_mean": float(g.mean()), "gain_min": float(g.min()), "gain_max": float(g.max()),
                    "zero_gains": int((g == 0).sum()), "one_gains": int((g == 1).sum()), "fixed_gain_frozen_bytes": 8*len(g),
                    "extra_readout_multiply_and_gather_units_per_all_node_origin": 2*len(g),
                    "test_operation_units": calibrated.total_operation_units, "parent_operation_units": parent.total_operation_units,
                    "test_algorithm_payload_bytes": calibrated.peak_algorithm_payload_bytes,
                    "parent_algorithm_payload_bytes": parent.peak_algorithm_payload_bytes,
                    "offline_solver_calls": child["calibration_cost"]["solver_calls"],
                    "offline_calibration_seconds": child["calibration_cost"].get("total_elapsed_seconds"),
                    "offline_design_array_bytes": child["calibration_cost"].get("design_array_bytes")})
            source = next(r for r in bundle["children"] if r["dataset"] == dataset and r["arm"] == arm and r["seed"] == SEEDS[0])
            tree = make_tree(source["data_manifest"]["p"], source["config"]["basis"])
            require(len(first["gains"]) == tree.N, "Gain vector and tree differ")
            for node, gain in enumerate(first["gains"]):
                gains.append({"dataset": dataset, "arm": arm, "node_id": node, "depth": int(tree.depths[node]),
                              "start": int(tree.start[node]), "mid": int(tree.mid[node]), "stop": int(tree.stop[node]), "gain": gain})
    jobs = freeze["baseline_study"]["all_training_jobs"]
    trials = [{key: row[key] for key in ("dataset", "model", "seed", "trial", "learning_rate", "validation_mse",
               "validation_mae", "validation_selection_score", "best_step")} for row in jobs if row["trial"] is not None]
    require(len(trials) == 120 and {(r["dataset"], r["model"], r["trial"]) for r in trials} ==
            {(d, m, i) for d in DATASETS for m in BASELINES for i in range(4)}, "All 120 baseline validation trials required")
    require(all(r["seed"] == SEEDS[0] and r["learning_rate"] > 0 and np.isfinite(r["validation_selection_score"]) for r in trials),
            "Invalid first-seed validation trial")
    temporal = []
    for dataset in DATASETS:
        arm, comparator = freeze["primary_selection"][dataset], best_mse[dataset]
        for seed in SEEDS:
            left = bundle["arrays"][(dataset, seed, "own", arm, "calibrated")]
            right = bundle["arrays"][(dataset, seed, "baseline", None, comparator)]
            differences = matched_difference(left, right)
            for metric, values in differences.items():
                temporal.extend({"dataset": dataset, "seed": seed, "metric": metric, "origin": int(origin),
                    "target_date": str(date), "baseline_posthoc_mean_mse": comparator, "cumulative_loss_difference": float(value)}
                    for origin, date, value in zip(left["origin"], left["target_date"], values, strict=True))
    return {"seed_metrics": frame, "all_method_summary": pd.DataFrame(summaries), "primary_table": pd.DataFrame(primary_table),
            "own_contributions": pd.DataFrame(contributions), "gain_transfer": pd.DataFrame(transfer),
            "direction_gains": pd.DataFrame(gains), "cost_gain_stats": pd.DataFrame(cost_rows),
            "baseline_validation_trials": pd.DataFrame(trials), "temporal_loss_difference": pd.DataFrame(temporal)}


def _save(fig, output, name):
    fig.savefig(output/(name+".png"), dpi=180, bbox_inches="tight")
    fig.savefig(output/(name+".pdf"), bbox_inches="tight", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def figures(data, output):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42})
    table = data["primary_table"]
    matrix = np.array([[float(table[(table.dataset == d) & (table.metric == m)].improvement_percent.iloc[0])
                        for m in ("mse", "mae")] for d in DATASETS])
    finite = np.abs(matrix[np.isfinite(matrix)])
    limit = max(1., float(finite.max(initial=0)))
    fig, ax = plt.subplots(figsize=(8, 6), layout="constrained")
    im = ax.imshow(np.ma.masked_invalid(matrix), cmap="RdBu", vmin=-limit, vmax=limit, aspect="auto")
    ax.set(xticks=[0, 1], xticklabels=["MSE", "MAE"], yticks=range(6), yticklabels=[NAMES[d] for d in DATASETS],
           title="T01  Primary vs strongest baseline mean\nPositive = lower primary loss; negative results retained")
    for i, d in enumerate(DATASETS):
        for j, m in enumerate(("mse", "mae")):
            row = table[(table.dataset == d) & (table.metric == m)].iloc[0]
            text = f"{matrix[i,j]:+.2f}%" if np.isfinite(matrix[i,j]) else "NA (zero baseline)"
            ax.text(j, i, text+"\n"+row.best_baseline_posthoc, ha="center", va="center",
                    color="white" if abs(matrix[i,j]) > .55*limit else "black")
    fig.colorbar(im, ax=ax, label="Signed improvement (%)")
    fig.supxlabel("Comparator is chosen per metric after evaluation for diagnosis; primary was fixed on validation.", fontsize=9)
    _save(fig, output, "T01_primary_baseline_heatmap")

    fig, axes = plt.subplots(6, 2, figsize=(11, 14), layout="constrained")
    part = data["own_contributions"]
    for i, d in enumerate(DATASETS):
        for j, metric in enumerate(("mse", "mae")):
            ax = axes[i, j]
            for sidx, seed in enumerate(SEEDS):
                values = part[(part.dataset == d) & (part.seed == seed) & (part.metric == metric) & part.primary_arm]
                y = [float(values[values.comparator == c].improvement_percent.iloc[0]) for c in ("full", "base")]
                ax.plot([0, 1], y, "o-", color=COLORS[sidx], label=str(seed))
            ax.axhline(0, color="black", lw=.8)
            ax.set(xticks=[0, 1], xticklabels=["Parent full", "Same-parent base"], title=f"{NAMES[d]} | {metric.upper()}", ylabel="Improvement (%)")
    axes[0, 0].legend(title="Seed", fontsize=8)
    fig.suptitle("T02  Primary arm: paired calibration and net-memory contribution\nEvery seed; positive means improvement. No confidence intervals.")
    _save(fig, output, "T02_paired_memory_contribution")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), layout="constrained")
    part = data["gain_transfer"]
    for ax, metric in zip(axes, ("mse", "mae"), strict=True):
        for i, d in enumerate(DATASETS):
            for arm in ARMS:
                subset = part[(part.dataset == d) & (part.arm == arm) & (part.metric == metric)]
                for row in subset.itertuples():
                    x = row.first_seed_val_improvement_percent
                    ax.scatter(x, row.this_seed_test_improvement_percent, c=COLORS[i], marker="^" if row.fitted_seed else "x", s=48,
                               alpha=.9 if arm == "refined" else .55)
                    if not row.fitted_seed:
                        ax.scatter(x, row.this_seed_val_improvement_percent, facecolors="none", edgecolors=COLORS[i], marker="o", s=45)
        ax.axhline(0, color="black", lw=.8); ax.axvline(0, color="black", lw=.8)
        ax.set(xlabel="First-seed fitted validation improvement (%)", ylabel="Same-parent improvement (%)", title=metric.upper())
    legend = [Line2D([0], [0], color=c, marker="o", ls="", label=NAMES[d]) for d, c in zip(DATASETS, COLORS, strict=True)]
    legend += [Line2D([0], [0], color="black", marker=m, ls="", markerfacecolor="none", label=label)
               for m, label in (("o", "Repeated seed: validation"), ("x", "Repeated seed: test"), ("^", "Fitted seed: test"))]
    axes[1].legend(handles=legend, fontsize=8, loc="best")
    fig.suptitle("T03  Fixed gains across seeds: dark refined arm, pale control arm\nFirst-seed validation is fitting evidence; test points are retrospective development evidence.")
    _save(fig, output, "T03_gain_transfer_scatter")

    fig, axes = plt.subplots(3, 2, figsize=(13, 9), layout="constrained")
    part = data["direction_gains"]
    for ax, d in zip(axes.flat, DATASETS, strict=True):
        subset = part[part.dataset == d]
        first = subset[subset.arm == ARMS[0]].sort_values("node_id")
        values = np.stack([subset[subset.arm == a].sort_values("node_id").gain.to_numpy() for a in ARMS])
        im = ax.imshow(values, cmap="viridis", vmin=0, vmax=1, aspect="auto")
        ax.set(title=NAMES[d], yticks=[0, 1], yticklabels=["Control", "Refined"], xticks=range(len(first)),
               xticklabels=[f"{r.node_id}/d{r.depth}" for r in first.itertuples()], xlabel="Node ID / tree depth")
        ax.tick_params(axis="x", rotation=90, labelsize=7)
    fig.colorbar(im, ax=list(axes.flat), label="Fixed post-tanh gain")
    fig.suptitle("T04  Direction gains, fixed from seed one and reused without refitting\nNode 0 is the mean direction; remaining nodes are orthogonal contrasts.")
    _save(fig, output, "T04_direction_gain_depth")

    fig, axes = plt.subplots(3, 2, figsize=(12, 10), layout="constrained")
    part = data["baseline_validation_trials"]
    for ax, d in zip(axes.flat, DATASETS, strict=True):
        for i, model in enumerate(BASELINES):
            rows = part[(part.dataset == d) & (part.model == model)].sort_values("learning_rate")
            ax.plot(rows.learning_rate, rows.validation_selection_score, "o-", color=COLORS[i], label=model)
            chosen = rows.sort_values(["validation_selection_score", "trial"]).iloc[0]
            ax.scatter([chosen.learning_rate], [chosen.validation_selection_score], marker="*", s=120, color=COLORS[i])
        ax.set(xscale="log", xlabel="Learning rate", ylabel="Validation minimax score", title=NAMES[d])
        ax.grid(alpha=.2)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("T05  Full baseline learning-rate landscape: 4 trials × 5 models × 6 tasks\nFirst seed only; stars follow the declared validation score and earliest-trial tie rule.")
    _save(fig, output, "T05_baseline_validation_landscape")

    fig, axes = plt.subplots(6, 2, figsize=(13, 16), layout="constrained")
    part = data["temporal_loss_difference"]
    for i, d in enumerate(DATASETS):
        for j, metric in enumerate(("mse", "mae")):
            ax, means = axes[i, j], []
            subset = part[(part.dataset == d) & (part.metric == metric)]
            for sidx, seed in enumerate(SEEDS):
                values = subset[subset.seed == seed].sort_values("origin")
                ax.plot(values.origin, values.cumulative_loss_difference, color=COLORS[sidx], lw=.8, alpha=.65, label=str(seed))
                means.append(values.cumulative_loss_difference.to_numpy())
            ax.plot(values.origin, np.mean(means, axis=0), color="black", lw=1.7, label="Three-seed mean")
            ax.axhline(0, color="grey", lw=.7)
            ax.set(title=f"{NAMES[d]} | {metric.upper()} vs {subset.baseline_posthoc_mean_mse.iloc[0]}",
                   xlabel="Forecast origin (entire test split)", ylabel="Cumulative primary − baseline loss")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("T06  Full chronological loss differences; negative favors primary\nComparator is the post-hoc strongest mean-MSE baseline, shared across both loss plots; no time-window selection.")
    _save(fig, output, "T06_full_temporal_loss_difference")


def render(bundle, output):
    output = Path(output).resolve()
    require(not output.exists() or output.is_dir() and not any(output.iterdir()), "Plot output must be new or empty")
    data = tables(bundle)
    output.mkdir(parents=True, exist_ok=True)
    for name, table in data.items():
        table.to_csv(output/(name+".csv"), index=False, na_rep="NA", float_format="%.17g")
    figures(data, output)
    primary, contributions = data["primary_table"], data["own_contributions"]
    lines = ["Phase-four development evidence: complete factual report", "",
        evaluation.SCOPE,
        "The primary alias uses 18 existing calibrated evaluations; it does not create additional predictions.",
        "Every loss is standardized, unclipped target MSE/MAE. Percentage = 100*(comparator-primary)/comparator.",
        "A zero comparator produces NA, never an invented percentage. Negative results are retained.",
        "Seed SD describes three training seeds, not independent data samples or a confidence interval.",
        "Best-baseline comparisons are retrospective diagnostics and never select the own model or its gains.", ""]
    for metric in ("mse", "mae"):
        rows = primary[primary.metric == metric]
        wins = int((rows.primary_mean < rows.best_baseline_mean).sum())
        ties = int((rows.primary_mean == rows.best_baseline_mean).sum())
        lines.append(f"{metric.upper()}: primary mean improves on the best baseline mean on {wins}/6 tasks, ties on {ties}/6, and worsens on {6-wins-ties}/6.")
    paired = contributions[contributions.primary_arm]
    for comparator in ("full", "base"):
        for metric in ("mse", "mae"):
            rows = paired[(paired.comparator == comparator) & (paired.metric == metric)]
            count = int((rows.calibrated_loss < rows.comparator_loss).sum())
            lines.append(f"Primary {metric.upper()} versus its same-parent {comparator}: strict improvement in {count}/18 paired seeds; all pairs appear in own_contributions.csv.")
    lines += ["", "Costs are declared scalar-operation/array-payload proxies and measured harness timings, not hardware FLOPs or universal CPU/GPU efficiency rankings.",
              "Offline calibration has a separate runtime/design-array record; numerical solver internals and loader overhead are not represented as a complete physical cost theorem.",
              "These figures test empirical consequences and expose failures; they do not prove theoretical assumptions or guarantee generalization."]
    (output/"interpretation.txt").write_text("\n".join(lines)+"\n", encoding="utf-8")
    for path, digest in bundle["inputs_sha256"].items():
        require(sha256(path) == digest, "Input changed while plotting")
    record = {"status": "complete", "scope": evaluation.SCOPE, "figure_types": FIGURES,
        "figure_count": 6, "test_evaluations": 216, "primary_evaluations_reused": 18,
        "baseline_validation_trials": 120, "test_selection_performed": False, "inference_performed": False,
        "pretest_freeze_sha256": bundle.get("pretest_freeze_sha256"),
        "input_files_sha256": bundle["inputs_sha256"], "plot_script_sha256": sha256(__file__),
        "output_files_sha256": {p.name: sha256(p) for p in sorted(output.iterdir()) if p.is_file()}}
    save_json(output/"figure_manifest.json", record)
    return record


def run(results="results/calibration_evaluation", output="figures/calibration"):
    result, destination = Path(results).resolve(), Path(output).resolve()
    require(not destination.is_relative_to(result) and not result.is_relative_to(destination), "Figure output must be separate from source results")
    return render(load_complete(result), destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", default="results/calibration_evaluation")
    parser.add_argument("--output", default="figures/calibration")
    args = parser.parse_args()
    report = run(args.results, args.output)
    print(json.dumps({key: report[key] for key in ("status", "figure_count", "test_evaluations", "scope")}))

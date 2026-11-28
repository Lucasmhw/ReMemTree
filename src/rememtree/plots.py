"""Evidence-driven figures for ReMemTree.

Every figure uses saved experiment artifacts. Missing evidence produces a skip
entry, never synthetic observations. Plots are descriptive; they do not prove a
theorem, certify clinical utility, or change the checkpoint-selection protocol.
Run: python -m rememtree.plots --results results --output figures
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd


class MissingEvidence(ValueError):
    """The requested figure cannot be supported by the available records."""


@dataclass
class Run:
    path: Path
    metrics: dict
    used: set[Path] = field(default_factory=set)

    @property
    def name(self):
        return self.path.name

    @property
    def dataset(self):
        return str(self.metrics.get("dataset", "unknown"))

    @property
    def model(self):
        return str(self.metrics.get("model", self.metrics.get("policy", "unknown")))

    @property
    def label(self):
        return f"{self.dataset} | {self.model} | s={self.metrics.get('seed', '?')} | D={self.metrics.get('horizon', '?')}"

    def table(self, name, columns=()):
        path = self.path / name
        if not path.exists():
            raise MissingEvidence(f"{self.name}: missing {name}")
        table = pd.read_csv(path)
        if len(table) == 0:
            raise MissingEvidence(f"{self.name}: empty {name}")
        absent = set(columns) - set(table.columns)
        if absent:
            raise MissingEvidence(f"{self.name}: {name} lacks {sorted(absent)}")
        self.used.add(path)
        return table

    def predictions(self):
        path = self.path / "predictions.npz"
        if not path.exists():
            raise MissingEvidence(f"{self.name}: missing predictions.npz")
        with np.load(path, allow_pickle=False) as data:
            out = {k: np.array(data[k]) for k in data.files}
        for key in ("y_true", "y_pred"):
            if key not in out:
                raise MissingEvidence(f"{path}: missing {key}")
            if out[key].ndim == 1:
                out[key] = out[key][:, None]
        if out["y_true"].shape != out["y_pred"].shape:
            raise ValueError(f"Prediction/target shape mismatch in {path}")
        if not np.isfinite(out["y_true"]).all() or not np.isfinite(out["y_pred"]).all():
            raise ValueError(f"Nonfinite prediction/target in {path}; refuse silent filtering")
        if len(out["y_true"]) < 3:
            raise MissingEvidence(f"{path}: fewer than 3 predictions")
        self.used.add(path)
        return out


def load_runs(results_root):
    """Load actual completed runs, in deterministic path order (not score order)."""
    root = Path(results_root)
    runs = []
    for path in sorted(root.rglob("metrics.json")):
        metrics = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(metrics, dict):
            continue
        run = Run(path.parent, metrics)
        run.used.add(path)
        runs.append(run)
    return runs


@dataclass
class Context:
    runs: list[Run]
    notes: list[str] = field(default_factory=list)
    selected_runs: list[str] = field(default_factory=list)
    evidence_records: list[dict] = field(default_factory=list)

    def benchmark_runs(self):
        """Do not turn debugging/sensitivity trials into extra benchmark seeds."""
        if any("suite_role" in r.metrics for r in self.runs):
            runs=[r for r in self.runs if r.metrics.get("suite_role")=="benchmark"]
            self.notes.append("Primary comparison includes only suite_role=benchmark; other and unmarked runs excluded.")
            if not runs:raise MissingEvidence("No suite_role=benchmark runs; debugging/sensitivity trials are not primary results")
        else:
            runs=self.runs
            self.notes.append("Legacy artifacts lack suite_role; all supplied runs included. Verify that this directory contains only matched final runs.")
        seen=set()
        for run in runs:
            key=(run.dataset,run.model,run.metrics.get("horizon",run.metrics.get("D",1)),run.metrics.get("seed"))
            if key in seen:
                raise MissingEvidence(f"Duplicate task/model/seed {key}; distinguish variants or suite roles before aggregation")
            seen.add(key)
        return runs

    def choose(self, artifact, columns=(), predicate=None):
        # Prefer the method being examined, then lexicographic paths. Never select
        # the best test score or the prettiest segment.
        role_order={"benchmark":0,"ablation":1,"sensitivity":2,"debug":4}
        ordered = sorted(self.runs, key=lambda r: (role_order.get(r.metrics.get("suite_role"),3),not ("remem" in r.model.lower() or r.model.lower()=="adaptive"), str(r.path)))
        errors = []
        for run in ordered:
            if predicate is not None and not predicate(run):continue
            try:
                data = run.predictions() if artifact == "predictions.npz" else run.table(artifact, columns)
                self.selected_runs.append(str(run.path))
                self.notes.append(f"Representative role: {run.metrics.get('suite_role','unmarked')}; chosen by role/method/path, never test score.")
                return run, data
            except MissingEvidence as exc:
                errors.append(str(exc))
        raise MissingEvidence("; ".join(errors[:4]) or "No completed runs found")

    def metric_frame(self, primary=False):
        records = []
        for run in (self.benchmark_runs() if primary else self.runs):
            row = {"run": run.name, "dataset": run.dataset, "model": run.model,
                   "horizon": run.metrics.get("horizon", run.metrics.get("D", 1)),
                   "seed": run.metrics.get("seed", np.nan)}
            for key, value in run.metrics.items():
                if isinstance(value, (int, float, str, bool)) or value is None:
                    row[key] = value
            config = run.metrics.get("config", {})
            if isinstance(config, dict):
                for key, value in config.items():
                    if isinstance(value, (int, float, str, bool)):
                        row["cfg_" + key] = value
            records.append(row)
            run.used.add(run.path / "metrics.json")
        if not records:
            raise MissingEvidence("No metrics.json records")
        return pd.DataFrame(records)


FIGURES: list[dict] = []


def figure(identifier, title, question, required):
    def decorate(fn):
        FIGURES.append(dict(id=identifier, title=title, question=question,
                            required=required, function=fn))
        return fn
    return decorate


def axes(title, xlabel=None, ylabel=None, size=(8.2, 4.7)):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=size, layout="constrained")
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold")
    if xlabel: ax.set_xlabel(xlabel)
    if ylabel: ax.set_ylabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=.18)
    return fig, ax


def numeric_frame(frame, columns):
    absent = set(columns) - set(frame.columns)
    if absent: raise MissingEvidence(f"Missing columns: {sorted(absent)}")
    out = frame.copy()
    for col in columns:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    if not np.isfinite(out[list(columns)].to_numpy(dtype=float)).all():
        raise MissingEvidence(f"Nonfinite/non-numeric values in {list(columns)}")
    return out


def _heatmap(data, title, label, cmap="viridis", center_zero=False):
    if data.size == 0: raise MissingEvidence("Empty heatmap")
    fig, ax = axes(title, size=(min(18,max(7, .9 * data.shape[1])), min(14,max(3.5, .45 * data.shape[0] + 1.7))))
    vals = data.to_numpy(float)
    finite = vals[np.isfinite(vals)]
    if not len(finite): raise MissingEvidence("No finite heatmap values")
    lim = float(np.max(np.abs(finite))) if center_zero else None
    image = ax.imshow(vals, aspect="auto", cmap=cmap,
                      vmin=-lim if center_zero and lim else None,
                      vmax=lim if center_zero and lim else None)
    xi=np.unique(np.linspace(0,len(data.columns)-1,min(24,len(data.columns))).astype(int))
    yi=np.unique(np.linspace(0,len(data.index)-1,min(40,len(data.index))).astype(int))
    ax.set_xticks(xi, [str(data.columns[x]) for x in xi], rotation=35, ha="right")
    ax.set_yticks(yi, [str(data.index[y]) for y in yi])
    if data.columns.name:ax.set_xlabel(str(data.columns.name))
    if data.index.name:ax.set_ylabel(str(data.index.name))
    ax.grid(False)
    if vals.size <= 100:
        for row in range(vals.shape[0]):
            for col in range(vals.shape[1]):
                if np.isfinite(vals[row, col]):
                    ax.text(col, row, f"{vals[row,col]:.3g}", ha="center", va="center", fontsize=8,
                            bbox={"facecolor":"white", "edgecolor":"none", "alpha":.75, "pad":1.2})
    fig.colorbar(image, ax=ax, label=label, shrink=.85)
    return fig


def _origin(data):
    return np.asarray(data.get("origin", np.arange(len(data["y_true"]))))


def _error(data):
    return data["y_pred"] - data["y_true"]


def _ecdf(values):
    values = np.sort(np.asarray(values, dtype=float).reshape(-1))
    values = values[np.isfinite(values)]
    if not len(values): raise MissingEvidence("No finite observations for ECDF")
    return values, np.arange(1, len(values)+1) / len(values)


def _thin(x, y, maximum=4000):
    stride = max(1, int(math.ceil(len(x)/maximum)))
    return x[::stride], y[::stride]


def _fixed_rule_provenance_caption(ctx, fig, caption):
    """Display source-label caveats without changing any values or ranks."""
    fig.suptitle(caption, x=.015, ha="left", fontsize=9, color="#4b5563")
    ctx.notes.append("persistence_raw and FullBasis/persistence_raw are source-checkpoint labels for the same unclipped last-observation rule, not independent forecasting methods. Fixed-rule checkpoint seed labels are not independent training repetitions. Values and execution-label ranks are retained unchanged.")
    return fig


@figure("F01", "Forecast error across tasks", "Which methods perform well on matched tasks?", "metrics.json: mse")
def metric_heatmap(ctx):
    df = numeric_frame(ctx.metric_frame(primary=True), ["mse"])
    ctx.notes.append("forecast_task comparison: same scored forecast task may use different lookback, clip, basis, or external pretraining. This is predictive performance, not an architecture-only causal comparison. Inspect each run's config/protocol and the separately verified summary evidence_manifest for exact target/scaler matching.")
    df["task"] = df["dataset"].astype(str) + "/D=" + df["horizon"].astype(str)
    fig = _heatmap(df.pivot_table(index="task", columns="model", values="mse", aggfunc="mean"),
                   "Mean test MSE by task (same scale within each task)", "MSE")
    return _fixed_rule_provenance_caption(ctx, fig,
        "Raw-persistence source labels share one rule; fixed-rule seeds are not refits.")


@figure("F02", "Skill relative to the saved reference", "Does the correction improve its own reference prediction?", "predictions.npz: baseline")
def reference_skill(ctx):
    rows=[]
    for run in ctx.benchmark_runs():
        try:
            d=run.predictions()
            if "baseline" not in d: continue
            base=float(np.mean((d["baseline"]-d["y_true"])**2))
            if base <= 0: continue
            rows.append({"task":f"{run.dataset}/D={run.metrics.get('horizon', '?')}", "model":run.model,
                         "skill":1-float(np.mean(_error(d)**2))/base})
        except MissingEvidence: pass
    if not rows: raise MissingEvidence("Need saved nonzero-error reference predictions")
    return _heatmap(pd.DataFrame(rows).pivot_table(index="task", columns="model", values="skill"),
                    "Relative skill: 1 - MSE / reference MSE", "Positive = improvement", "coolwarm", True)


@figure("F03", "Matched-task rank map", "Are results consistent across tasks?", "metrics.json: >=2 models on common tasks")
def rank_map(ctx):
    df=numeric_frame(ctx.metric_frame(primary=True), ["mse"])
    ctx.notes.append("forecast_task comparison: ranks match dataset/horizon coverage, not input context or training budget. Lookback/clip/basis/zero-shot differences remain disclosed in configs/protocols and the summary report; exact target/scaler alignment must be verified by summarize_results --comparison-scope forecast_task.")
    df["task"]=df.dataset.astype(str)+"/D="+df.horizon.astype(str)
    table=df.pivot_table(index="task",columns="model",values="mse").dropna()
    if table.shape[1]<2 or table.shape[0]<1: raise MissingEvidence("Need at least two models on a common task")
    fig = _heatmap(table.rank(axis=1, method="average"), "Ranks on fully matched tasks only", "Rank (lower better)", "viridis_r")
    return _fixed_rule_provenance_caption(ctx, fig,
        "Ranks describe listed execution labels, including duplicate raw-persistence labels.")


@figure("F04", "Seed sensitivity", "How much does initialization affect results?", "metrics.json: >=2 seeds per group")
def seed_distribution(ctx):
    df=numeric_frame(ctx.metric_frame(primary=True), ["mse", "seed"])
    groups=[(key,g) for key,g in df.groupby(["dataset","horizon","model"],sort=True) if g.seed.nunique()>=2]
    if not groups: raise MissingEvidence("At least two distinct seeds required")
    if len(groups)>16:
        task=groups[0][0][:2];groups=[(k,g) for k,g in groups if k[:2]==task]
        ctx.notes.append(f"Many tasks: first eligible task {task} displayed, chosen lexicographically, with all its methods/seeds.")
    fig,ax=axes("Seed variability within displayed tasks", ylabel="Test MSE", size=(12,5))
    ax.boxplot([g.mse.to_numpy() for _,g in groups], showfliers=False)
    ax.set_xticks(range(1,len(groups)+1),["/".join(map(str,k)) for k,_ in groups])
    for i,(_,g) in enumerate(groups):
        ax.scatter(np.linspace(i+1-.12,i+1+.12,len(g)),g.mse,s=28,zorder=3)
    ax.tick_params(axis="x",rotation=35)
    return _fixed_rule_provenance_caption(ctx, fig,
        "Fixed-rule seed labels are not independent training repetitions.")


@figure("F05", "Horizon response", "How does difficulty change with prediction lead?", "metrics.json: >=2 horizons")
def horizon_response(ctx):
    df=numeric_frame(ctx.metric_frame(primary=True),["mse","horizon"])
    if df.horizon.nunique()<2: raise MissingEvidence("Multiple forecast horizons required")
    fig,ax=axes("Single-target forecast error versus lead", "Prediction lead D", "Test MSE")
    displayed=0
    for key,g in df.groupby(["dataset","model"],sort=True):
        if g.horizon.nunique()<2:continue
        s=g.groupby("horizon").mse.mean().sort_index()
        ax.plot(s.index,s.values,"o-",label=" / ".join(key))
        displayed+=1
    if not displayed:raise MissingEvidence("Different horizons exist only across unmatched dataset/model groups")
    ctx.notes.append("Only dataset/model groups with at least two executed leads are displayed; seed counts may differ by lead and are not confidence intervals.")
    ax.legend(fontsize=7)
    return fig


@figure("F06", "Error-cost tradeoff", "Is lower error worth its complete accounted cost?", "metrics.json: resource_cost,mse")
def pareto_error_cost(ctx):
    df=ctx.metric_frame(primary=True)
    if "resource_cost" not in df:raise MissingEvidence("No complete resource-cost records")
    missing=df.resource_cost.isna()
    if missing.any():
        ctx.notes.append("Methods without a calibrated complete-cost kernel are omitted, not assigned zero cost: "+", ".join(sorted(df.loc[missing,"model"].unique())))
    df=numeric_frame(df.loc[~missing],["resource_cost","mse"])
    if not len(df):raise MissingEvidence("All methods have unavailable complete resource cost")
    tasks=df.groupby(["dataset","horizon"],sort=True)
    key,g=next(iter(tasks))
    for price in ("cfg_lambda_memory","cfg_lambda_compute","cfg_lambda_M","cfg_lambda_C","lambda_memory","lambda_compute"):
        if price in g and g[price].dropna().nunique()>1:
            raise MissingEvidence(f"Costs have different {price}; select matched resource-price runs first")
    ctx.notes.append(f"Task selected lexicographically: {key}; costs must use the same prices and units.")
    fig,ax=axes(f"Measured error-cost tradeoff | {key}","Accounted resource cost", "Test MSE")
    for model,group in g.groupby("model"):
        ax.scatter(group.resource_cost,group.mse,label=model,s=45)
    pts=g[["resource_cost","mse"]].to_numpy(); front=[]
    for point in pts[np.lexsort((pts[:,1],pts[:,0]))]:
        if not front or point[1]<front[-1][1]: front.append(point)
    if len(front)>1:
        front=np.array(front);ax.plot(front[:,0],front[:,1],"--",color="gray",label="Observed nondominated envelope")
    ax.legend(fontsize=8)
    return _fixed_rule_provenance_caption(ctx, fig,
        "Raw-persistence source labels denote the same fixed rule.")


@figure("F07", "Training and validation trajectories", "Did optimization stabilize before selection?", "train_log.csv: train_loss,val_mse")
def learning_curves(ctx):
    run,t=ctx.choose("train_log.csv",["train_loss","val_mse"])
    x=t["step"] if "step" in t else np.arange(len(t))
    fig,ax=axes("Training trajectory | "+run.name,"Training step","Training objective (SSE + regularization)")
    ax.plot(x,t.train_loss,label="train objective",color="C0")
    valid=t.val_mse.notna()
    ax2=ax.twinx();ax2.plot(np.asarray(x)[valid],t.loc[valid,"val_mse"],"o-",color="C1",markersize=3,label="validation MSE");ax2.set_ylabel("Validation MSE")
    ax.legend(loc="upper left");ax2.legend(loc="upper right")
    ctx.notes.append("Separate y axes: training objective and coordinate MSE need not have the same units.")
    return fig


@figure("F08", "Optimization-validation phase portrait", "Does fitting training data continue to improve validation?", "train_log.csv: train_loss,val_mse")
def optimization_phase(ctx):
    run,t=ctx.choose("train_log.csv",["train_loss","val_mse"])
    # Validation is deliberately evaluated only at scheduled checkpoints.
    t=t.dropna(subset=["train_loss","val_mse"])
    if len(t)<2:raise MissingEvidence("Need at least two scheduled validation evaluations")
    t=numeric_frame(t,["train_loss","val_mse"])
    fig,ax=axes("Optimization/validation trajectory | "+run.name,"Training objective","Validation MSE")
    points=ax.scatter(t.train_loss,t.val_mse,c=np.arange(len(t)),cmap="viridis",s=27)
    ax.plot(t.train_loss,t.val_mse,color="gray",alpha=.35,lw=.7)
    fig.colorbar(points,ax=ax,label="Log-record order")
    return fig


@figure("F09", "Gradient norm trace", "Were gradients finite and stable?", "train_log.csv: grad_norm")
def gradient_trace(ctx):
    run,t=ctx.choose("train_log.csv",["grad_norm"])
    fig,ax=axes("Gradient norm | "+run.name,"Log-record order","Gradient Euclidean norm")
    ax.plot(t.grad_norm); ax.set_yscale("symlog",linthresh=1e-5)
    return fig


@figure("F10", "Learning-rate schedule", "Which optimization schedule was actually used?", "train_log.csv: lr")
def learning_rate_trace(ctx):
    run,t=ctx.choose("train_log.csv",["lr"])
    fig,ax=axes("Actual learning rate | "+run.name,"Log-record order","Learning rate")
    ax.step(np.arange(len(t)),t.lr,where="post")
    return fig


@figure("F11", "Prediction and truth overlay", "What does a fixed unselected test interval look like?", "predictions.npz")
def prediction_overlay(ctx):
    run,d=ctx.choose("predictions.npz")
    n=min(240,len(d["y_true"]));x=_origin(d)[:n]
    fig,ax=axes("First test segment, variable 0 | "+run.name,"Prediction origin","Standardized value (unclipped target)")
    ax.plot(x,d["y_true"][:n,0],label="observed target",color="black",lw=1.4)
    ax.plot(x,d["y_pred"][:n,0],label="issued prediction",lw=1)
    for name in ("baseline","persistence"):
        if name in d: ax.plot(x,d[name][:n,0],label=name,lw=.8,alpha=.65)
    ax.legend(fontsize=8)
    ctx.notes.append("First 240 origins and first variable chosen before looking at errors; not a best-case selection.")
    return fig


@figure("F12", "Signed residual timeline", "When are predictions systematically high or low?", "predictions.npz")
def residual_timeline(ctx):
    run,d=ctx.choose("predictions.npz");e=_error(d)
    fig,ax=axes("Residual timeline | "+run.name,"Prediction origin","Prediction minus truth")
    x=_origin(d);ax.plot(*_thin(x,e.mean(axis=1)),label="mean across variables",lw=.8)
    lo,hi=np.quantile(e,[.1,.9],axis=1)
    xs,los=_thin(x,lo);_,his=_thin(x,hi);ax.fill_between(xs,los,his,alpha=.18,label="10-90% across variables")
    ax.axhline(0,color="black",lw=.7);ax.legend()
    ctx.notes.append("Shading is across-variable dispersion, not a predictive confidence interval.")
    return fig


@figure("F13", "Residual distribution", "Are errors asymmetric or heavy-tailed?", "predictions.npz")
def residual_distribution(ctx):
    run,d=ctx.choose("predictions.npz")
    fig,ax=axes("Signed residual distribution | "+run.name,"Prediction minus truth","Density")
    ax.hist(_error(d).ravel(),bins=55,density=True,alpha=.7)
    ax.axvline(0,color="black",lw=.8)
    return fig


@figure("F14", "Prediction-truth joint density", "Are scale and extreme values represented correctly?", "predictions.npz")
def prediction_truth_density(ctx):
    run,d=ctx.choose("predictions.npz");y=d["y_true"].ravel();p=d["y_pred"].ravel()
    fig,ax=axes("Prediction/truth density | "+run.name,"Observed target","Issued prediction")
    image=ax.hexbin(y,p,gridsize=45,bins="log",mincnt=1,cmap="viridis")
    lo=min(y.min(),p.min());hi=max(y.max(),p.max());ax.plot([lo,hi],[lo,hi],"--",color="C3")
    fig.colorbar(image,ax=ax,label="Log-count shading")
    return fig


@figure("F15", "Binned regression reliability", "Do predicted levels correspond to observed average levels?", "predictions.npz")
def regression_reliability(ctx):
    run,d=ctx.choose("predictions.npz");p=d["y_pred"].ravel();y=d["y_true"].ravel()
    bins=pd.qcut(p,q=10,duplicates="drop")
    groups=pd.DataFrame({"prediction":p,"truth":y,"bin":bins}).groupby("bin",observed=True)
    avg=groups[["prediction","truth"]].mean();count=groups.size()
    if len(avg)<2: raise MissingEvidence("Predictions have insufficient distinct levels")
    fig,ax=axes("Point-forecast reliability | "+run.name,"Mean prediction within bin","Mean truth within bin")
    ax.plot(avg.prediction,avg.truth,"o-");lo=min(avg.min());hi=max(avg.max());ax.plot([lo,hi],[lo,hi],"--",color="gray")
    for (_,row),n in zip(avg.iterrows(),count):ax.annotate(str(n),(row.prediction,row.truth),fontsize=6)
    ctx.notes.append("Descriptive point regression plot; not probabilistic interval coverage. Labels are bin counts.")
    return fig


@figure("F16", "Per-variable error", "Which variables benefit or suffer?", "predictions.npz")
def per_variable_error(ctx):
    run,d=ctx.choose("predictions.npz");e=_error(d)
    fig,ax=axes("Per-variable squared error | "+run.name,"Variable index","Mean squared error")
    ax.bar(np.arange(e.shape[1]),np.mean(e**2,axis=0),label="model",alpha=.8)
    if "baseline" in d:ax.plot(np.mean((d["baseline"]-d["y_true"])**2,axis=0),"o-",color="C1",label="reference")
    ax.legend()
    return fig


@figure("F17", "Residual dependence map", "Does unexplained cross-variable structure remain?", "predictions.npz: >=2 variables")
def residual_correlation(ctx):
    run,d=ctx.choose("predictions.npz");e=_error(d)
    if e.shape[1]<2:raise MissingEvidence("At least two variables required")
    corr=np.corrcoef(e,rowvar=False)
    return _heatmap(pd.DataFrame(corr),"Residual correlation | "+run.name,"Pearson correlation","coolwarm",True)


@figure("F18", "Residual autocorrelation", "Is temporal dependence left in prediction errors?", "predictions.npz")
def residual_autocorrelation(ctx):
    run,d=ctx.choose("predictions.npz");e=_error(d);maxlag=min(60,len(e)//4)
    if maxlag<2:raise MissingEvidence("Insufficient trajectory length")
    fig,ax=axes("Residual autocorrelation | "+run.name,"Lag in prediction origins","Autocorrelation")
    for j in range(min(4,e.shape[1])):
        z=e[:,j]-e[:,j].mean();den=z@z
        if den>0:ax.plot(range(maxlag+1),[1.]+[z[:-k]@z[k:]/den for k in range(1,maxlag+1)],label=f"variable {j}")
    ax.axhline(0,color="black",lw=.5);ax.legend()
    ctx.notes.append("No iid significance bands are drawn for dependent time series.")
    return fig


@figure("F19", "Residual frequency spectrum", "Which error timescales remain?", "predictions.npz")
def residual_spectrum(ctx):
    run,d=ctx.choose("predictions.npz");e=_error(d);n=len(e)
    z=e-e.mean(axis=0);power=np.abs(np.fft.rfft(z,axis=0))**2/n
    freq=np.fft.rfftfreq(n)
    fig,ax=axes("Residual periodogram | "+run.name,"Cycles per prediction origin","Mean spectral power")
    ax.plot(freq[1:],power[1:].mean(axis=1));ax.set_yscale("log")
    ctx.notes.append("Frequency assumes equally spaced saved prediction origins; inspect origin gaps before interpretation.")
    if len(np.unique(np.diff(_origin(d))))>1:raise MissingEvidence("Irregular saved origins; uniform-grid periodogram would mislead")
    return fig


@figure("F20", "Absolute-error ECDF", "How frequent are large point errors?", "predictions.npz")
def absolute_error_ecdf(ctx):
    run,d=ctx.choose("predictions.npz")
    fig,ax=axes("Absolute-error distribution | "+run.name,"Absolute error","Cumulative fraction")
    ax.plot(*_ecdf(np.abs(_error(d))),label="model")
    for name in ("baseline","persistence"):
        if name in d:ax.plot(*_ecdf(np.abs(d[name]-d["y_true"])),label=name)
    ax.legend()
    return fig


@figure("F21", "Cumulative gain ledger", "When does the model accumulate improvement over reference?", "predictions.npz: baseline")
def cumulative_gain(ctx):
    run,d=ctx.choose("predictions.npz")
    if "baseline" not in d:raise MissingEvidence("Missing baseline prediction array")
    gain=np.mean((d["baseline"]-d["y_true"])**2-_error(d)**2,axis=1)
    fig,ax=axes("Cumulative squared-error improvement | "+run.name,"Prediction origin","Cumulative reference MSE minus model MSE")
    ax.plot(_origin(d),np.cumsum(gain));ax.axhline(0,color="black",lw=.7)
    ctx.notes.append("Empirical cumulative difference versus this saved reference; not a proven regret bound.")
    return fig


@figure("F22", "Rolling prediction error", "How does performance change across the stream?", "predictions.npz")
def rolling_error(ctx):
    run,d=ctx.choose("predictions.npz");n=len(d["y_true"]);window=min(128,max(4,n//20))
    fig,ax=axes(f"Trailing {window}-origin MSE | "+run.name,"Prediction origin","Rolling MSE")
    for name in ("y_pred","baseline","persistence"):
        if name in d:
            loss=np.mean((d[name]-d["y_true"])**2,axis=1)
            ax.plot(_origin(d),pd.Series(loss).rolling(window,min_periods=window).mean(),label=name)
    ax.legend();ctx.notes.append("Trailing windows use only positions through the displayed origin; this is post-hoc evaluation.")
    return fig


@figure("F23", "Error by target-change magnitude", "Are abrupt changes associated with forecast failures?", "predictions.npz")
def error_conditioned_on_change(ctx):
    run,d=ctx.choose("predictions.npz");y=d["y_true"];change=np.sqrt(np.mean(np.diff(y,axis=0)**2,axis=1))
    loss=np.mean(_error(d)[1:]**2,axis=1);binid=pd.qcut(change,q=6,duplicates="drop")
    t=pd.DataFrame({"change":change,"loss":loss,"bin":binid}).groupby("bin",observed=True).agg(change=("change","mean"),loss=("loss","mean"),n=("loss","size"))
    if len(t)<2:raise MissingEvidence("Insufficient distinct target changes")
    fig,ax=axes("Error conditional on realized target change | "+run.name,"RMS change between adjacent realized targets","Mean squared prediction error")
    ax.plot(t.change,t.loss,"o-")
    ctx.notes.append("Realized future changes are used only for retrospective diagnosis, never as controller inputs.")
    return fig


@figure("F24", "Latency tail distribution", "What do typical and tail prediction costs look like?", "trace.csv: wall_ms")
def latency_ecdf(ctx):
    run,t=ctx.choose("trace.csv",["wall_ms"])
    fig,ax=axes("Per-origin runtime distribution | "+run.name,"Elapsed milliseconds","Cumulative fraction")
    ax.plot(*_ecdf(t.wall_ms))
    for q in (.5,.95,.99):
        value=np.quantile(t.wall_ms,q);ax.axvline(value,lw=.7,ls="--",label=f"p{q*100:g}={value:.3g}")
    ax.legend(fontsize=8)
    ctx.notes.append("Runtime depends on hardware, instrumentation, warm-up, and synchronization protocol.")
    return fig


@figure("F25", "Latency versus actual updates", "Does work count explain runtime?", "trace.csv: update_calls,wall_ms")
def latency_vs_updates(ctx):
    run,t=ctx.choose("trace.csv",["update_calls","wall_ms"])
    fig,ax=axes("Update work and latency | "+run.name,"Actual state-update calls","Elapsed milliseconds")
    if "controller_ms" in t:
        image=ax.scatter(t.update_calls,t.wall_ms,c=t.controller_ms,cmap="plasma",s=10,alpha=.55)
        fig.colorbar(image,ax=ax,label="Controller milliseconds")
    else:ax.scatter(t.update_calls,t.wall_ms,s=10,alpha=.5)
    return fig


@figure("F26", "Memory component ledger", "Do controller and archive dominate node storage?", "trace.csv: memory_bytes,controller_bytes,archive_bytes")
def memory_components(ctx):
    run,t=ctx.choose("trace.csv",["memory_bytes","controller_bytes","archive_bytes"])
    fig,ax=axes("Reported memory components | "+run.name,"Prediction origin","Bytes")
    x=t["origin"] if "origin" in t else np.arange(len(t))
    # memory_bytes is TOTAL accounted memory; do not stack it on top of subsets.
    ax.plot(x,t.memory_bytes,label="total accounted")
    ax.plot(x,t.controller_bytes,label="controller")
    ax.plot(x,t.archive_bytes,label="pending audit archive")
    ax.legend();ctx.notes.append("Components are drawn separately because total may include them; no double-counting stack.")
    return fig


@figure("F27", "Controller overhead share", "How much runtime is spent choosing structures?", "trace.csv: controller_ms,wall_ms")
def controller_overhead(ctx):
    run,t=ctx.choose("trace.csv",["controller_ms","wall_ms"])
    valid=t.wall_ms>0
    if not valid.any():raise MissingEvidence("No positive measured runtime")
    ratio=100*t.loc[valid,"controller_ms"]/t.loc[valid,"wall_ms"]
    fig,ax=axes("Controller runtime / total runtime | "+run.name,"Share (%)","Origin count")
    ax.hist(ratio,bins=40)
    ctx.notes.append("Assumes wall_ms includes controller time. Values above 100% indicate timing-schema inconsistency.")
    return fig


@figure("F28", "Active versus resident nodes", "How much selected computation is kept in memory?", "trace.csv: active_nodes,resident_nodes")
def active_resident_timeline(ctx):
    run,t=ctx.choose("trace.csv",["active_nodes","resident_nodes"])
    x=t["origin"] if "origin" in t else np.arange(len(t))
    fig,ax=axes("Selected and retained structure | "+run.name,"Prediction origin","Node count")
    ax.step(x,t.active_nodes,where="post",label="active")
    ax.step(x,t.resident_nodes,where="post",label="resident")
    ax.legend();return fig


@figure("F29", "Replay work ledger", "When is computation spent reconstructing memory?", "trace.csv: update_calls,replayed_steps")
def replay_work(ctx):
    run,t=ctx.choose("trace.csv",["update_calls","replayed_steps"])
    x=t["origin"] if "origin" in t else np.arange(len(t))
    fig,ax=axes("State-update and replay work | "+run.name,"Prediction origin","Update calls")
    ax.plot(x,t.update_calls,label="all state updates",lw=.8)
    ax.plot(x,t.replayed_steps,label="replayed updates (subset)",lw=.8)
    ax.legend();return fig


@figure("F30", "Selected-node activity raster", "Which output tasks receive resources over time?", "selected.csv: block,node; trace.csv: block")
def node_activity_raster(ctx):
    run,t=ctx.choose("selected.csv",["block","node"])
    t=t[["block","node"]].drop_duplicates();t["active"]=1.
    matrix=t.pivot(index="node",columns="block",values="active").fillna(0)
    trace=run.table("trace.csv",["block"])
    nodes=range(len(run.metrics["rho_by_node"])) if run.metrics.get("rho_by_node") else matrix.index
    matrix=matrix.reindex(index=nodes,columns=sorted(trace.block.unique()),fill_value=0)
    fig=_heatmap(matrix,"Node selection raster | "+run.name,"Selected (1) / not listed (0)","Blues")
    ctx.notes.append("Absence means not selected only if selected.csv logs every selected node in each evaluated block.")
    return fig


@figure("F31", "Replay precision map", "Does the controller allocate different recovery lengths?", "selected.csv: block,node,w; trace.csv: block")
def replay_length_map(ctx):
    run,t=ctx.choose("selected.csv",["block","node","w"])
    matrix=t.pivot_table(index="node",columns="block",values="w",aggfunc="first")
    trace=run.table("trace.csv",["block"])
    nodes=range(len(run.metrics["rho_by_node"])) if run.metrics.get("rho_by_node") else matrix.index
    matrix=matrix.reindex(index=nodes,columns=sorted(trace.block.unique()))
    return _heatmap(matrix,"Selected replay grades | "+run.name,"w; blank = inactive", "magma")


@figure("F32", "Selection-probability distribution", "Are rare sampled choices producing large inverse weights?", "selected.csv: pi")
def probability_distribution(ctx):
    run,t=ctx.choose("selected.csv",["pi"]);p=np.asarray(t.pi,float)
    if np.any((p<=0)|(p>1)):raise ValueError("Selected pi must be in (0,1]")
    fig,ax=axes("Recorded inclusion probabilities | "+run.name,"Actual unconditional inclusion probability","Selected-record count")
    ax.hist(p,bins=np.geomspace(max(p.min()*.95,1e-15),1,35));ax.set_xscale("log")
    ctx.notes.append("Selection-conditioned histogram, not the full policy distribution over all unselected modes.")
    return fig


@figure("F33", "Correction-coefficient raster", "How do selected tasks modify predictions?", "selected.csv: node,coefficient,origin or block")
def coefficient_raster(ctx):
    run,t=ctx.choose("selected.csv",["node","coefficient"])
    time="origin" if "origin" in t else "block"
    if time not in t:raise MissingEvidence("Need origin or block")
    matrix=t.pivot_table(index="node",columns=time,values="coefficient",aggfunc="mean")
    return _heatmap(matrix,"Observed correction coefficients | "+run.name,"Coefficient; blank = unrecorded","coolwarm",True)


@figure("F34", "Node duty-cycle profile", "Which residual directions are used most often?", "selected.csv: block,node; trace.csv: block")
def node_duty_cycle(ctx):
    run,t=ctx.choose("selected.csv",["block","node"])
    if (run.path/"trace.csv").exists():
        trace=run.table("trace.csv",["block"]);blocks=trace.block.nunique()
    else:raise MissingEvidence("Need trace block count, including empty configurations")
    counts=t[["node","block"]].drop_duplicates().groupby("node").size()/blocks
    if run.metrics.get("rho_by_node"):
        counts=counts.reindex(range(len(run.metrics["rho_by_node"])),fill_value=0)
    fig,ax=axes("Fraction of all blocks selecting each node | "+run.name,"Node identifier","Duty cycle")
    ax.bar(counts.index.astype(str),counts.values);ax.set_ylim(0,1)
    return fig


@figure("F35", "Resident/replay mode composition", "How does execution policy change over blocks?", "selected.csv: block,node,mode; trace.csv: block")
def mode_composition(ctx):
    run,t=ctx.choose("selected.csv",["block","node","mode"])
    trace=run.table("trace.csv",["block"]);blocks=np.sort(trace.block.unique())
    unique=t[["block","node","mode"]].drop_duplicates()
    counts=pd.crosstab(unique.block,unique["mode"]).reindex(blocks,fill_value=0)
    fig,ax=axes("Execution modes across blocks | "+run.name,"Control block","Selected node count")
    ax.stackplot(counts.index,*[counts[c].to_numpy() for c in counts.columns],labels=list(counts.columns),alpha=.8,step="post")
    ax.legend();return fig


@figure("F36", "Memory-age distribution", "Are old summaries actually retained?", "selected.csv: age,mode")
def memory_age_ecdf(ctx):
    run,t=ctx.choose("selected.csv",["age","mode"])
    fig,ax=axes("Recorded memory ages | "+run.name,"Updates since last zero anchor","Cumulative fraction")
    for mode,g in t.groupby("mode"):
        vals=pd.to_numeric(g.age,errors="coerce").dropna()
        if len(vals):ax.plot(*_ecdf(vals),label=str(mode))
    if not ax.lines:raise MissingEvidence("No numeric age records")
    ax.legend();return fig


@figure("F37", "Recovery certificate audit", "Do measured state errors stay below the claimed bound?", "theory_checks.csv: state_error,state_bound,w")
def recovery_certificate(ctx):
    run,t=ctx.choose("theory_checks.csv",["state_error","state_bound","w"])
    t=numeric_frame(t,["state_error","state_bound","w"])
    fig,ax=axes("Actual error versus mathematical bound | "+run.name,"Real-arithmetic state-error bound","Measured state error")
    points=ax.scatter(t.state_bound,t.state_error,c=t.w,cmap="viridis",s=24)
    hi=max(t.state_bound.max(),t.state_error.max(),1e-15);ax.plot([0,hi],[0,hi],"--",color="C3",label="error = bound")
    fig.colorbar(points,ax=ax,label="Replay length");ax.legend()
    ctx.notes.append(f"Observed violations at tolerance 1e-10: {int((t.state_error>t.state_bound+1e-10).sum())}. Numerical checks do not replace proof or provide interval-certified floating-point bounds.")
    return fig


@figure("F38", "Recovery-length response", "How tight is the exponential restoration bound?", "theory_checks.csv: w,state_error,state_bound")
def recovery_length_response(ctx):
    run,t=ctx.choose("theory_checks.csv",["w","state_error","state_bound"])
    g=t.groupby("w")[["state_error","state_bound"]].agg("max").sort_index()
    fig,ax=axes("Worst observed recovery discrepancy by length | "+run.name,"Replay length w","State error")
    ax.plot(g.index,g.state_error,"o-",label="maximum measured")
    ax.plot(g.index,g.state_bound,"s--",label="maximum mathematical bound")
    ax.set_yscale("symlog",linthresh=1e-12);ax.legend()
    return fig


@figure("F39", "Prediction sensitivity audit", "Does restoration error propagate to outputs as bounded?", "theory_checks.csv: coefficient_error,coefficient_bound,w")
def coefficient_certificate(ctx):
    run,t=ctx.choose("theory_checks.csv",["coefficient_error","coefficient_bound","w"])
    fig,ax=axes("Readout error versus mathematical bound | "+run.name,"Real-arithmetic coefficient-error bound","Measured coefficient error")
    image=ax.scatter(t.coefficient_bound,t.coefficient_error,c=t.w,cmap="plasma",s=22)
    hi=max(t.coefficient_bound.max(),t.coefficient_error.max(),1e-15);ax.plot([0,hi],[0,hi],"--",color="gray")
    fig.colorbar(image,ax=ax,label="Replay length")
    return fig


def moving_block_bootstrap(values, block_length, draws=1200, seed=731):
    """Circular moving-block bootstrap means; a sensitivity diagnostic, not proof."""
    values=np.asarray(values,float);n=len(values)
    if n<2*block_length:raise MissingEvidence("Trajectory too short for at least two bootstrap blocks")
    rng=np.random.default_rng(seed);blocks=math.ceil(n/block_length);out=np.empty(draws)
    offsets=np.arange(block_length)
    for i in range(draws):
        indices=((rng.integers(0,n,size=blocks)[:,None]+offsets)%n).ravel()[:n]
        out[i]=values[indices].mean()
    return out


@figure("F40", "Paired temporal bootstrap gain", "Is the observed gain stable to resampling time blocks?", "predictions.npz: baseline; sufficiently long test stream")
def paired_bootstrap_gain(ctx):
    run,d=ctx.choose("predictions.npz")
    if "baseline" not in d:raise MissingEvidence("Need baseline")
    gain=np.mean((d["baseline"]-d["y_true"])**2-_error(d)**2,axis=1)
    lead=int(run.metrics.get("horizon",1));length=max(lead,int(round(len(gain)**(1/3))))
    means=moving_block_bootstrap(gain,length);low,high=np.quantile(means,[.025,.975])
    fig,ax=axes("Paired block-bootstrap gain | "+run.name,"Mean reference MSE minus model MSE","Bootstrap count")
    ax.hist(means,bins=45,alpha=.75);ax.axvline(0,color="black",ls="--")
    ax.axvline(low,color="C3",label=f"95% percentile interval [{low:.4g}, {high:.4g}]");ax.axvline(high,color="C3")
    ax.legend(fontsize=8)
    ctx.notes.append(f"Circular blocks, length={length}, draws=1200, seed=731. Fixed trained model; not uncertainty over model retraining. Nonstationary coverage is not guaranteed.")
    return fig


@figure("F41", "Worst-error event profile", "Which failures dominate aggregate error?", "predictions.npz")
def worst_error_profile(ctx):
    run,d=ctx.choose("predictions.npz");loss=np.mean(_error(d)**2,axis=1)
    order=np.argsort(-loss,kind="stable")[:min(20,len(loss))]
    fig,ax=axes("Largest test failures (explicit retrospective selection) | "+run.name,"Rank among worst test errors","MSE at origin")
    ax.bar(np.arange(len(order)),loss[order]);ax.set_xticks(np.arange(len(order)),[str(_origin(d)[i]) for i in order],rotation=60)
    ax.set_xlabel("Prediction origin, ordered from largest error")
    ctx.notes.append("Worst-event selection is deliberate failure analysis, never checkpoint tuning or best-case presentation.")
    return fig


@figure("F42", "Configuration sensitivity", "Does a conclusion survive different resource budgets?", "metrics.json: varying config K or W, same task/model")
def configuration_sensitivity(ctx):
    df=numeric_frame(ctx.metric_frame(),["mse"])
    if "suite_role" in df and (df.suite_role=="sensitivity").any():
        df=df[df.suite_role.isin(["sensitivity","benchmark"])]
        ctx.notes.append("Sensitivity figure uses sensitivity trials plus their benchmark anchors.")
    match=None
    for param in ("cfg_K","cfg_budget","cfg_W","cfg_buffer_size","cfg_kappa"):
        if param not in df:continue
        fixed=[p for p in ("cfg_K","cfg_budget","cfg_W","cfg_buffer_size","cfg_kappa","cfg_H","cfg_lookback","cfg_feature_dim","cfg_state_dim","cfg_lambda_M","cfg_lambda_C","cfg_eta","cfg_epsilon") if p in df and p!=param]
        groups=[(k,g) for k,g in df.groupby(["dataset","horizon","model"]+fixed,sort=True,dropna=False)
                if g[param].nunique()>1 and ("suite_role" not in g or not (df.suite_role=="sensitivity").any() or (g.suite_role=="sensitivity").any())]
        if groups:
            match=(param,*groups[0]);ctx.notes.append("Held constant among recorded execution/capacity parameters: "+", ".join(fixed));break
    if match is None:raise MissingEvidence("Need actual matched-task/model runs varying K, W, or kappa")
    param,key,group=match
    series=group.groupby(param).mse.agg(["mean","min","max"]).sort_index()
    fig,ax=axes(f"Observed sensitivity | {key[:3]}",param.removeprefix("cfg_"),"Test MSE")
    ax.plot(series.index,series["mean"],"o-");ax.fill_between(series.index.to_numpy(float),series["min"],series["max"],alpha=.2)
    ctx.notes.append("Band is observed min-max across available runs, not a confidence interval. Check other hyperparameters before attributing causality.")
    return fig


@figure("F43", "Paired execution ablation", "Which implemented execution changes alter performance for the same trained predictor?", "metrics.json: ablation,seed,checkpoint_sha256,data_sha256")
def ablation_contrast(ctx):
    df=numeric_frame(ctx.metric_frame(),["mse"])
    if "suite_role" in df and (df.suite_role=="ablation").any():
        df=df[df.suite_role=="ablation"]
        ctx.notes.append("Ablation figure uses only suite_role=ablation trials.")
    key="ablation" if "ablation" in df else "cfg_ablation"
    if key not in df:raise MissingEvidence("Need at least two recorded ablation labels")
    labelled=df[key].notna() & df[key].astype(str).str.strip().ne("")
    if (~labelled).any():
        ctx.notes.append(f"Excluded {int((~labelled).sum())} unlabelled ablation records before task/seed/checkpoint matching. Retrained structural ablations are not same-checkpoint execution variants.")
    df=df.loc[labelled].copy()
    if df[key].nunique()<2:raise MissingEvidence("Need at least two recorded ablation labels")
    if any(c not in df for c in ("seed","checkpoint_sha256","data_sha256")):
        raise MissingEvidence("Paired execution ablation requires seeds, checkpoint and dataset hashes")
    groups=[(task,g) for task,g in df.groupby(["dataset","horizon"],sort=True) if g[key].dropna().nunique()>=2]
    if not groups:raise MissingEvidence("Need matched-task ablations")
    task,g=groups[0]
    labels=sorted(g[key].dropna().unique())
    shared=set.intersection(*[set(g.loc[g[key]==label,"seed"]) for label in labels])
    if not shared:raise MissingEvidence("No shared seed across ablation variants")
    g=g[g.seed.isin(shared)]
    if g.groupby([key,"seed"]).size().max()>1:
        raise MissingEvidence("Duplicate ablation/seed records; disambiguate configurations")
    for seed,paired in g.groupby("seed"):
        if paired.checkpoint_sha256.isna().any() or paired.checkpoint_sha256.nunique()!=1 or paired.data_sha256.isna().any() or paired.data_sha256.nunique()!=1:
            raise MissingEvidence(f"Seed {seed}: execution ablations must share checkpoint and data hashes")
    s=g.groupby(key).mse.mean()
    if len(s)<2:raise MissingEvidence("Need matched-task ablations")
    import textwrap
    fig,ax=axes(f"Paired execution ablations | {task}","Ablation variant","Mean test MSE",size=(10.8,5.2))
    ax.bar(np.arange(len(s)),s)
    ax.set_xticks(np.arange(len(s)),[textwrap.fill(str(label),22) for label in s.index],fontsize=8)
    for seed,paired in g.groupby("seed"):
        values=paired.set_index(key).reindex(s.index).mse.to_numpy()
        ax.plot(np.arange(len(s)),values,"o-",color="black",alpha=.3,markersize=3,lw=.6)
    ctx.notes.append(f"Paired common seeds: {sorted(shared)}; same checkpoint and data hash verified within each seed. Thin lines link seeds, not confidence intervals.")
    ctx.notes.append("No unexecuted ablation is displayed. Variants changing assumptions cannot inherit the original theorem automatically.")
    return fig


@figure("F44", "Artifact evidence coverage", "Which claimed experiments have auditable evidence?", "metrics.json run directories")
def evidence_coverage(ctx):
    if not ctx.runs:raise MissingEvidence("No runs")
    names=["metrics.json","train_log.csv","predictions.npz","trace.csv","selected.csv","theory_checks.csv","reload_check.json","evaluation_reload_check.json"]
    rows=[]
    for run in ctx.runs:
        presence={name:int((run.path/name).exists()) for name in names}
        rows.append({"run":run.name,"model":run.model,"role":run.metrics.get("suite_role","unmarked"),**presence})
        ctx.evidence_records.append({"run":str(run.path),"dataset":run.dataset,"horizon":run.metrics.get("horizon"),"seed":run.metrics.get("seed"),"model":run.model,"suite_role":run.metrics.get("suite_role","unmarked"),"artifact_presence":presence})
        run.used.add(run.path/"metrics.json")
    frame=pd.DataFrame(rows)
    if len(frame)>32:
        table=frame.groupby(["role","model"],sort=True)[names].mean()
        counts=frame.groupby(["role","model"],sort=True).size()
        table.index=[f"{a}/{b} (n={counts.loc[(a,b)]})" for a,b in table.index]
        ctx.notes.append("Many runs: display artifact availability fraction by suite role and model; every run's presence vector remains in manifest.evidence_records. No missing artifact is imputed.")
        label="Fraction of recorded runs with artifact"
    else:
        table=frame.set_index("run")[names];label="Present (1) / missing (0)"
    ctx.notes.append("Some artifacts intentionally do not apply to external baselines; presence is not validation. Training and test reload reports have different file identities.")
    return _heatmap(table,"Artifact availability (presence is not validity)",label,"Greens")


@figure("F45", "Train-validation MSE gap", "Does supervised fitting generalize to the held-out validation period?", "train_log.csv: train_mse,val_mse")
def train_validation_gap(ctx):
    run,t=ctx.choose("train_log.csv",["train_mse","val_mse"])
    fig,ax=axes("Same-unit train/validation MSE | "+run.name,"Log-record order","Coordinate MSE")
    x=np.arange(len(t));valid=t[["train_mse","val_mse"]].notna().all(axis=1)
    ax.plot(x,t.train_mse,label="training MSE");ax.plot(x[valid],t.loc[valid,"val_mse"],"o-",markersize=3,label="validation MSE")
    ax.fill_between(x[valid],t.loc[valid,"train_mse"],t.loc[valid,"val_mse"],alpha=.13,label="gap at validation checkpoints")
    ax.legend();return fig


@figure("F46", "Node mode-switch transitions", "How often does structure actually split, close or change execution?", "selected.csv: block,node,mode; trace.csv: block")
def node_mode_transitions(ctx):
    run,t=ctx.choose("selected.csv",["block","node","mode"]);tr=run.table("trace.csv",["block"])
    table=t.pivot_table(index="block",columns="node",values="mode",aggfunc="first").reindex(sorted(tr.block.unique())).fillna("off")
    if run.metrics.get("rho_by_node"):
        table=table.reindex(columns=range(len(run.metrics["rho_by_node"])),fill_value="off")
    values=sorted(set(table.to_numpy().ravel()));count=pd.DataFrame(0,index=values,columns=values)
    for i in range(1,len(table)):
        for a,b in zip(table.iloc[i-1],table.iloc[i]):count.loc[a,b]+=1
    return _heatmap(count,"Node execution transition counts | "+run.name,"Count","Blues")


@figure("F47", "One-step contraction audit", "Do two initial states move closer under the same new input?", "contraction_checks.csv: before_distance,after_distance,contraction_bound,node")
def contraction_audit(ctx):
    run,t=ctx.choose("contraction_checks.csv",["before_distance","after_distance","contraction_bound","node"])
    fig,ax=axes("Same-input contraction audit | "+run.name,"Distance before common update","Distance after common update")
    pts=ax.scatter(t.before_distance,t.after_distance,c=t.node,cmap="viridis",s=20,alpha=.75,label="measured")
    ax.scatter(t.before_distance,t.contraction_bound,marker="_",color="C3",s=25,label="mathematical upper bound")
    hi=max(t.before_distance.max(),t.after_distance.max(),1e-15);ax.plot([0,hi],[0,hi],"--",color="gray",label="no contraction")
    fig.colorbar(pts,ax=ax,label="Node identifier");ax.legend(fontsize=8)
    ctx.notes.append("Frozen parameters and identical new input are essential; finite floating-point checks are not proof.")
    return fig


@figure("F48", "Recovery-to-loss bound audit", "Does the one-direction forecast-loss change fit the propagated bound?", "theory_checks.csv: loss_difference,loss_bound,w")
def loss_bound_audit(ctx):
    run,t=ctx.choose("theory_checks.csv",["loss_difference","loss_bound","w"])
    fig,ax=axes("Recovery effect on bounded squared loss | "+run.name,"Real-arithmetic loss-difference bound","Observed absolute loss difference")
    pts=ax.scatter(t.loss_bound,t.loss_difference,c=t.w,cmap="plasma",s=20,alpha=.65)
    hi=max(t.loss_bound.max(),t.loss_difference.max(),1e-15);ax.plot([0,hi],[0,hi],"--",color="gray")
    fig.colorbar(pts,ax=ax,label="Replay length")
    ctx.notes.append("Each row changes one node while other coefficients remain full-history; bounded model-scale SSE, not standardized unclipped MSE. Diagnostic shadow computation is excluded from deployment cost and reported separately.")
    return fig


@figure("F49", "Uncorrectable common-direction floor", "How much observed error is forced by the fixed reference and zero-sum correction?", "graph_zero_sum=True; predictions.npz: y_true,y_pred,baseline; zero-sum correction verified")
def common_direction_floor(ctx):
    if not any(r.metrics.get("graph_zero_sum") is True for r in ctx.runs):
        raise MissingEvidence("No graph_zero_sum=True contrast run; a full basis with a mean direction is outside this zero-sum floor, not a failed model")
    eligible=lambda r: r.metrics.get("graph_zero_sum") is True
    run,d=ctx.choose("predictions.npz",predicate=eligible)
    if "baseline" not in d:raise MissingEvidence("Need the saved issued reference prediction")
    baseline=np.asarray(d["baseline"],float)
    if baseline.shape!=d["y_true"].shape or not np.isfinite(baseline).all():
        raise ValueError("Reference must have the same finite target shape")
    if baseline.shape[1]<2:raise MissingEvidence("The contrast model requires at least two target variables")
    correction=d["y_pred"]-baseline
    p=baseline.shape[1]
    scale=max(1.,float(np.max(np.abs(baseline))),float(np.max(np.abs(d["y_pred"]))))
    zero_tolerance=512*np.finfo(float).eps*p*scale
    zero_defect=float(np.max(np.abs(correction.sum(axis=1))))
    if zero_defect>zero_tolerance:
        raise MissingEvidence(f"Zero-sum architecture check fails: max |sum correction|={zero_defect:.6g} > tolerance {zero_tolerance:.6g}; no floor claim")
    floor=np.mean(d["y_true"]-baseline,axis=1)**2
    actual=np.mean(_error(d)**2,axis=1)
    loss_tolerance=512*np.finfo(float).eps*max(1.,float(actual.max()),float(floor.max()))
    if np.min(actual-floor)<-loss_tolerance:
        raise ValueError("Observed MSE violates the zero-sum floor beyond the numerical audit tolerance")
    cumulative_actual=np.cumsum(actual)
    share=np.divide(np.cumsum(floor),cumulative_actual,out=np.full_like(actual,np.nan),where=cumulative_actual>0)
    import matplotlib.pyplot as plt
    fig,(ax,ratio)=plt.subplots(2,1,figsize=(10,7),sharex=True,layout="constrained",gridspec_kw={"height_ratios":[2,1]})
    origin=_origin(d)
    ax.plot(*_thin(origin,actual),lw=.7,alpha=.7,label="Actual per-origin MSE")
    ax.plot(*_thin(origin,floor),lw=1.1,label="Fixed common-direction floor")
    ax.set_title("Zero-sum correction limitation | "+run.label,loc="left",fontweight="bold")
    ax.set_ylabel("Unclipped standardized target MSE");ax.legend(fontsize=8)
    ratio.plot(*_thin(origin,share),color="C3",label="Cumulative floor / cumulative MSE")
    ratio.set_xlabel("Prediction origin");ratio.set_ylabel("Cumulative share");ratio.set_ylim(-.02,1.02)
    ratio.axhline(1,color="gray",ls="--",lw=.7);ratio.legend(fontsize=8)
    for axis in (ax,ratio):axis.grid(alpha=.18);axis.spines[["top","right"]].set_visible(False)
    ctx.notes.append("Algebraic architecture floor: mean(prediction-baseline)=0 implies per-origin MSE >= mean(truth-baseline)^2. This holds for the saved unclipped standardized target; it is not a Bayes noise floor or a success guarantee.")
    ctx.notes.append("Only graph_zero_sum=True runs are eligible. Full bases including a common-mean direction are outside this claim; exclusion is not a model failure.")
    ctx.notes.append(f"Checked all {len(actual)} origins: max absolute correction sum={zero_defect:.6g}, zero-sum tolerance={zero_tolerance:.6g}; minimum MSE-minus-floor={float(np.min(actual-floor)):.6g}, loss tolerance={loss_tolerance:.6g}. These are finite floating-point checks, not interval certificates.")
    if len(actual)>4000:ctx.notes.append("All origins checked; trajectory display thinned deterministically to at most about 4000 points.")
    ctx.evidence_records.append({"kind":"zero_sum_architecture_floor","run":str(run.path),"target_scale":"train_standardized_unclipped","n_origins":len(actual),"variables":p,"max_absolute_correction_sum":zero_defect,"zero_sum_tolerance":zero_tolerance,"sum_floor":float(floor.sum()),"sum_observed_mse":float(actual.sum()),"final_floor_share":float(share[-1]) if np.isfinite(share[-1]) else None})
    run.used.add(run.path/"metrics.json")
    return fig


def _fixed_trajectory_ledger(run):
    """Reconstruct the saved numerical cost ledger; never rerun a controller."""
    names=("model_sse_sum","resource_cost","total_operation_units","cleanup_retained_payload_word_steps")
    if any(run.metrics.get(name) is None for name in names):
        raise MissingEvidence(f"{run.name}: need {', '.join(names)} for complete repricing")
    values={name:float(run.metrics[name]) for name in names}
    if any(not np.isfinite(value) or value<0 for value in values.values()):
        raise ValueError(f"{run.name}: nonfinite/negative aggregate ledger")
    config=run.metrics.get("config",{})
    if any(config.get(name) is None for name in ("lambda_M","lambda_C")):
        raise MissingEvidence(f"{run.name}: missing explicit original resource prices")
    prices=np.asarray([config["lambda_M"],config["lambda_C"]],float)
    if not np.isfinite(prices).all() or (prices<0).any():raise ValueError("Resource prices must be finite and nonnegative")
    trace=numeric_frame(run.table("trace.csv",["origin","memory_bytes"]),["origin","memory_bytes"])
    if (trace.memory_bytes<0).any():raise ValueError("Memory byte counts cannot be negative")
    data=run.predictions()
    for key in ("origin","target_index","model_y_true","model_y_pred"):
        if key not in data:raise MissingEvidence(f"{run.name}: predictions lack {key}")
    n=len(data["y_true"])
    if data["origin"].shape!=(n,) or data["target_index"].shape!=(n,) or len(trace)!=n:
        raise ValueError(f"{run.name}: prediction/trace/index lengths differ")
    if not np.all(np.diff(data["origin"])>0) or not np.array_equal(data["target_index"],data["origin"]+int(run.metrics.get("horizon",1))):
        raise ValueError(f"{run.name}: origin order or target delay is inconsistent")
    if not np.array_equal(trace.origin.to_numpy(),data["origin"]):
        raise ValueError(f"{run.name}: trace and prediction origins differ")
    model_true=np.asarray(data["model_y_true"],float);model_pred=np.asarray(data["model_y_pred"],float)
    if model_true.shape!=data["y_true"].shape or model_pred.shape!=model_true.shape or not np.isfinite(model_true).all() or not np.isfinite(model_pred).all():
        raise ValueError(f"{run.name}: invalid model-scale arrays")
    measured_loss=float(np.sum((model_pred-model_true)**2))
    if not np.isclose(measured_loss,values["model_sse_sum"],rtol=5e-9,atol=5e-9):
        raise ValueError(f"{run.name}: bounded loss total disagrees with saved predictions")
    memory=float(trace.memory_bytes.sum()/8)+values["cleanup_retained_payload_word_steps"]
    computation=values["total_operation_units"]
    reconstructed=float(prices[0]*memory+prices[1]*computation)
    if not np.isclose(reconstructed,values["resource_cost"],rtol=5e-9,atol=5e-9):
        raise ValueError(f"{run.name}: original price ledger mismatch: reconstructed={reconstructed}, reported={values['resource_cost']}")
    run.used.add(run.path/"metrics.json")
    return dict(run=run,data=data,loss=measured_loss,memory_word_steps=memory,operation_units=computation,prices=prices,resource_cost=values["resource_cost"],ledger_absolute_difference=abs(reconstructed-values["resource_cost"]))


@figure("F50", "Frozen-trajectory break-even regions", "At which positive resource prices would the same saved adaptive trajectory beat full retention or uniform replay?", "Matched benchmark adaptive/full_retain/uniform_16; predictions, trace.memory_bytes and complete total/cleanup cost fields")
def frozen_trajectory_break_even(ctx):
    runs=ctx.benchmark_runs()
    candidates=[r for r in runs if r.model=="adaptive" and r.metrics.get("split","test")=="test"]
    if not candidates:raise MissingEvidence("Need benchmark adaptive test trajectory")
    def order(r):return (r.dataset,int(r.metrics.get("horizon",1)),int(r.metrics.get("seed",-1)),str(r.path))
    adaptive=sorted(candidates,key=order)[0]
    task=order(adaptive)[:3]
    competitors=[]
    for name in ("full_retain","uniform_16"):
        matched=[r for r in runs if r.model==name and order(r)[:3]==task and r.metrics.get("split","test")=="test"]
        if len(matched)!=1:raise MissingEvidence(f"First preselected task/seed {task}: need exactly one matched {name}, found {len(matched)}")
        other=matched[0]
        for identity in ("checkpoint_sha256","data_sha256"):
            if not adaptive.metrics.get(identity) or adaptive.metrics.get(identity)!=other.metrics.get(identity):
                raise MissingEvidence(f"First task/seed {task}: {name} has missing/different {identity}")
        competitors.append(other)
    ledgers=[_fixed_trajectory_ledger(r) for r in [adaptive,*competitors]]
    reference=ledgers[0]
    for entry in ledgers[1:]:
        for key in ("origin","target_index","y_true","model_y_true"):
            if not np.array_equal(reference["data"][key],entry["data"][key]):
                raise MissingEvidence(f"{entry['run'].name}: mismatched {key}; trajectories are not paired")
        if not np.array_equal(reference["prices"],entry["prices"]):
            raise MissingEvidence("Original price settings differ; use a matched-price suite before interpreting this paired map")
    original_M,original_C=reference["prices"]
    anchor_M=original_M if original_M>0 else 1e-6
    anchor_C=original_C if original_C>0 else 1e-8
    grid_M=np.logspace(np.log10(anchor_M)-3,np.log10(anchor_M)+3,121)
    grid_C=np.logspace(np.log10(anchor_C)-3,np.log10(anchor_C)+3,121)
    xx,yy=np.meshgrid(grid_M,grid_C)
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    fig,axs=plt.subplots(1,2,figsize=(12,5.4),layout="constrained")
    colors=["#E4AB8B","#75B8C5"]
    for ax,entry in zip(axs,ledgers[1:]):
        dl=reference["loss"]-entry["loss"]
        dm=reference["memory_word_steps"]-entry["memory_word_steps"]
        dc=reference["operation_units"]-entry["operation_units"]
        difference=dl+xx*dm+yy*dc
        ax.pcolormesh(xx,yy,(difference<0).astype(int),cmap=ListedColormap(colors),vmin=0,vmax=1,shading="nearest",rasterized=True)
        if difference.min()<0<difference.max():ax.contour(xx,yy,difference,levels=[0],colors="black",linewidths=1)
        if (difference<0).all():
            ax.text(.5,.03,"Adaptive lower throughout this displayed grid",transform=ax.transAxes,ha="center",fontsize=8,bbox={"facecolor":"white","alpha":.8,"edgecolor":"none"})
        elif not (difference<0).any():
            ax.text(.5,.03,"No strictly lower adaptive total in this grid",transform=ax.transAxes,ha="center",fontsize=8,bbox={"facecolor":"white","alpha":.8,"edgecolor":"none"})
        if original_M>0 and original_C>0:ax.scatter([original_M],[original_C],marker="*",s=90,c="black",zorder=3)
        ax.set_xscale("log");ax.set_yscale("log")
        ax.set_xlabel("Storage price lambda_M (per word-step)");ax.set_ylabel("Work price lambda_C (per operation unit)")
        ax.set_title(f"adaptive minus {entry['run'].model}\nDelta loss={dl:.3g}; Delta M={dm:.3g}; Delta C={dc:.3g}",fontsize=10)
        handles=[Patch(facecolor=colors[1],label="Adaptive lower total"),Patch(facecolor=colors[0],label="Adaptive not lower")]
        if original_M>0 and original_C>0:
            from matplotlib.lines import Line2D
            handles.append(Line2D([],[],marker="*",linestyle="none",color="black",label="Original prices"))
        ax.legend(handles=handles,fontsize=7,loc="best")
        ctx.evidence_records.append({"kind":"frozen_trajectory_price_comparison","task":list(task),"adaptive_run":str(adaptive.path),"comparison_run":str(entry["run"].path),"delta_bounded_sse":dl,"delta_memory_word_steps":dm,"delta_operation_units":dc,"condition":"delta_bounded_sse + lambda_M*delta_memory_word_steps + lambda_C*delta_operation_units < 0","original_lambda_M":float(original_M),"original_lambda_C":float(original_C),"original_adaptive_resource_cost":reference["resource_cost"],"original_comparison_resource_cost":entry["resource_cost"],"adaptive_ledger_absolute_difference":reference["ledger_absolute_difference"],"comparison_ledger_absolute_difference":entry["ledger_absolute_difference"]})
    fig.suptitle(f"Repricing frozen realized trajectories | {task[0]}, D={task[1]}, seed={task[2]}\nController actions are held fixed; no policy rerun at new prices",fontsize=11,fontweight="bold")
    ctx.selected_runs.extend(str(r.path) for r in [adaptive,*competitors])
    ctx.notes.append(f"Task and seed selected lexicographically before reading scores: {task}. No substitution of a later favorable task when matching evidence is absent.")
    ctx.notes.append("Complete recorded ledger checked: M=sum(trace.memory_bytes/8)+cleanup_retained_payload_word_steps; C=total_operation_units (including declared initialization/tail work); original resource_cost=lambda_M*M+lambda_C*C. Checkpoint/data hashes, prediction origins, target indices, target arrays, and original prices match.")
    ctx.notes.append("Ledger and bounded loss equality checks use numpy.isclose with rtol=5e-9 and atol=5e-9; recorded differences remain in the manifest.")
    ctx.notes.append("This is algebraic repricing of already realized trajectories: delta bounded model-scale SSE + lambda_M*delta M + lambda_C*delta C. A different price would generally change adaptive choices; this figure is not an experiment rerunning the controller at those prices and not a system-wide superiority theorem. Unpriced disk I/O and physical RAM/FLOPs remain outside the declared numeric proxy.")
    ctx.notes.append("Positive price grid is fixed to six orders of magnitude centered on the original prices; a zero original price uses the documented display anchor 1e-6 (storage) or 1e-8 (work), not a score-selected interval.")
    return fig


def generate_all(results_root, output_root, only=None, strict=False, exclude_datasets=(), exclusion_reason=''):
    """Export PNG/PDF pairs and a provenance manifest; return the manifest.

    ``strict`` makes unexpected plotting/data errors fail the CLI. Missing optional
    evidence is always an explicit skip. Figure selection never uses test scores.
    """
    import matplotlib
    matplotlib.use("Agg",force=True)
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.titlesize":12,
                         "pdf.fonttype":42,"ps.fonttype":42,"savefig.dpi":170,
                         "axes.prop_cycle":plt.cycler(color=["#126D8A","#CE713C","#527F52","#85609B","#BD4256","#8B7E4D"])})
    output=Path(output_root);output.mkdir(parents=True,exist_ok=True)
    runs=load_runs(results_root)
    excluded=set((exclude_datasets,) if isinstance(exclude_datasets,str) else exclude_datasets)
    available={run.dataset for run in runs}
    if excluded-available:
        raise ValueError(f"Unknown excluded dataset names: {sorted(excluded-available)}")
    reason=exclusion_reason or (
        "Explicit user-requested Weather cleaning protocol: retain original archives, present weather_clean; no score-based selection."
        if excluded=={"weather"} else "Explicit caller-selected presentation scope; no automatic score-based selection.")
    excluded_records=[{"dataset":run.dataset,"metrics":str((run.path/"metrics.json").resolve()),
        "metrics_sha256":hashlib.sha256((run.path/"metrics.json").read_bytes()).hexdigest(),
        "suite_role":run.metrics.get("suite_role")} for run in runs if run.dataset in excluded]
    source_run_count=len(runs)
    runs=[run for run in runs if run.dataset not in excluded]
    if excluded and not runs:raise ValueError("No runs retained after explicit dataset exclusion")
    exclusion={"datasets":sorted(excluded),"reason":reason if excluded else "",
        "run_count":len(excluded_records),"runs":excluded_records,
        "benchmark_run_count":sum(row["suite_role"]=="benchmark" for row in excluded_records),
        "scope":"presentation only; source artifacts unchanged; run verify_artifacts on the full archive separately"}
    manifest={"schema_version":1,"results_root":str(Path(results_root).resolve()),
              "selection_rule":"Prefer benchmark role, then ReMemTree, then lexicographic path; no test-score-based representative selection. Primary aggregates use benchmark role when present.",
              "interpretation":"Descriptive empirical evidence, not proof or clinical validation",
              "source_run_count":source_run_count,"dataset_exclusion":exclusion,
              "run_count":len(runs),"figures":[]}
    for spec in FIGURES:
        if only and spec["id"] not in only:continue
        for run in runs:run.used.clear()
        ctx=Context(runs);record={k:v for k,v in spec.items() if k!="function"}
        try:
            fig=spec["function"](ctx)
            stem=spec["id"]+"_"+spec["function"].__name__
            paths=[]
            for ext in ("png","pdf"):
                path=output/(stem+"."+ext);fig.savefig(path,bbox_inches="tight",facecolor="white");paths.append(str(path.resolve()))
            record.update(status="generated",outputs=paths)
        except MissingEvidence as exc:
            record.update(status="skipped",reason=str(exc))
        except Exception as exc:
            record.update(status="error",reason=f"{type(exc).__name__}: {exc}")
        finally:
            plt.close("all")
        sources=sorted({p for run in runs for p in run.used})
        record["sources"]=[{"path":str(p.resolve()),"sha256":hashlib.sha256(p.read_bytes()).hexdigest()} for p in sources]
        record["representative_runs"]=ctx.selected_runs
        record["notes"]=ctx.notes
        if excluded:record["notes"].append(f"Explicit presentation exclusion {sorted(excluded)}: {reason}; see top-level dataset_exclusion for source paths/counts. Original archives are not deleted or modified.")
        if ctx.evidence_records:record["evidence_records"]=ctx.evidence_records
        manifest["figures"].append(record)
    manifest["counts"]={s:sum(r["status"]==s for r in manifest["figures"]) for s in ("generated","skipped","error")}
    (output/"figure_manifest.json").write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding="utf-8")
    lines=["# ReMemTree evidence figures", "", "Each figure links to saved experimental evidence. A skipped figure is not an experimental result.", "", "| Figure | Status | Question |", "|---|---|---|"]
    if excluded:
        lines[2:2]=[f"Presentation excludes datasets {sorted(excluded)} ({len(excluded_records)} run directories). Reason: {reason}",
                    "Full source paths/hashes are preserved in figure_manifest.json; source archives remain unchanged.",""]
    for r in manifest["figures"]:
        title=r["title"]
        if r["status"]=="generated":title=f"[{title}]({Path(r['outputs'][0]).name})"
        lines.append(f"| {r['id']} {title} | {r['status']} | {r['question']} |")
    (output/"INDEX.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    if strict and manifest["counts"]["error"]:raise RuntimeError(f"Plot errors: {manifest['counts']['error']}; inspect figure_manifest.json")
    return manifest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",default="results")
    parser.add_argument("--output",default="figures")
    parser.add_argument("--only",nargs="*",help="Optional IDs such as F11 F37")
    parser.add_argument("--strict",action="store_true",help="Return failure for unexpected data or rendering errors")
    parser.add_argument("--exclude-datasets",nargs="*",default=[],help="Explicit presentation-only scope, e.g. weather after user-requested cleaning")
    parser.add_argument("--exclusion-reason",default="",help="Record the user/protocol reason; never select exclusions from scores")
    args=parser.parse_args()
    result=generate_all(args.results,args.output,set(args.only) if args.only else None,args.strict,args.exclude_datasets,args.exclusion_reason)
    print(json.dumps(result["counts"],sort_keys=True))


if __name__=="__main__":main()

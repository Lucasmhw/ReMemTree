"""Pinned upstream TSLib models under the shared direct-horizon protocol.

The neural architectures are imported from the public Time-Series-Library
source, never replaced with local lookalikes.  In this experiment pred_len=1
means one vector output, whose label is y[t+horizon].  This differs from the
papers' usual multi-step benchmark and is recorded in every checkpoint.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path, PurePosixPath
import sys
import time
from types import SimpleNamespace
import uuid
import zipfile

import numpy as np
import requests
import torch
from torch import nn

from .data import load_dataset
from .train import training_label_mask, require_observed_heldout, validation_minimax_score
from .utils import seed_everything, save_json, sha256, environment, CSVLogger


TSLIB_COMMIT = "4e938a1767106324dd753b2a44832bf870a0252e"
TSLIB_REPOSITORY = "https://github.com/thuml/Time-Series-Library"
TSLIB_ARCHIVE_URL = f"https://codeload.github.com/thuml/Time-Series-Library/zip/{TSLIB_COMMIT}"
DEFAULT_TSLIB_ROOT = Path(__file__).resolve().parents[2] / "third_party" / "Time-Series-Library"
SUPPORTED_BASELINES = ("DLinear", "PatchTST", "iTransformer", "TSMixer", "TimesNet", "TimeMixer")
SOURCE_MANIFEST = ".rememtree-source.json"
PROTOCOL = {
    "name": "shared_direct_horizon_v1",
    "upstream_pred_len": 1,
    "label": "y[t+horizon], within the same chronological split",
    "inputs": "oldest-to-current window; same train-only scaling and clipping as ReMemTree",
    "calendar_markers": "none; no future markers or future decoder values",
    "validation_selection": "lowest validation per-coordinate MSE; earliest strict minimum",
    "paper_equivalence": False,
    "implementation_attribution": "official TSLib repository implementation; TSMixer is the TSLib variant",
    "timesnet_evaluation": "one origin per batch; upstream FFT selection otherwise depends on other batch windows",
}


def baseline_selection_metric(config: dict) -> str:
    metric=config.get('selection_metric','model_scale')
    if not isinstance(metric,str) or metric not in {
            'model_scale','standardized_unclipped_mse','validation_minimax_mse_mae'}:
        raise ValueError('selection_metric must be model_scale, standardized_unclipped_mse or validation_minimax_mse_mae')
    return metric


def baseline_selection_normalizers(config: dict) -> dict | None:
    """Validate fixed, externally supplied scales before source or data access."""
    if baseline_selection_metric(config)!='validation_minimax_mse_mae':
        return None
    try:
        normalizers={'mse':config['selection_mse_normalizer'],
                     'mae':config['selection_mae_normalizer']}
    except KeyError as error:
        raise ValueError('Minimax requires both fixed selection normalizers') from error
    validation_minimax_score(0.,0.,normalizers)
    return {key:float(value) for key,value in normalizers.items()}


def baseline_protocol(config: dict) -> dict:
    """Declare actual checkpoint selection without mutating the legacy protocol."""
    metric=baseline_selection_metric(config)
    protocol=dict(PROTOCOL)
    if metric!='model_scale':
        protocol.update(selection_metric=metric,
            validation_selection='lowest train-standardized UNCLIPPED validation per-coordinate MSE; earliest strict minimum',
            validation_target_scale='(raw validation target - training mean) / training std; predictions multiplied by sqrt(p); no target clipping')
    if metric=='validation_minimax_mse_mae':
        protocol.update(
            validation_selection='lowest max(UNCLIPPED standardized validation MSE / fixed source MSE, MAE / fixed source MAE); earliest strict minimum',
            selection_normalizers=baseline_selection_normalizers(config))
    return protocol


def _digest(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def verify_tslib(root: str | Path = DEFAULT_TSLIB_ROOT) -> dict:
    """Reject a changed pin or changed Python source before importing code."""
    root = Path(root).resolve()
    manifest_path = root / SOURCE_MANIFEST
    if not manifest_path.exists():
        raise FileNotFoundError(f"Fetch pinned baseline source first: python scripts/fetch_baselines.py --root {root}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("commit") != TSLIB_COMMIT or manifest.get("repository") != TSLIB_REPOSITORY:
        raise ValueError("TSLib source pin does not match this adapter")
    expected = manifest.get("source_file_sha256", {})
    if not expected:
        raise ValueError("Source manifest has no source hashes")
    actual_sources = {
        path.relative_to(root).as_posix() for path in root.rglob("*")
        if path.is_file() and (path.suffix == ".py" or path.name.lower().startswith("license"))
    }
    if set(expected) != actual_sources:
        raise ValueError("Pinned TSLib source file set changed")
    for relative, digest in expected.items():
        path = (root / relative).resolve()
        if not path.is_relative_to(root) or not path.is_file() or sha256(path) != digest:
            raise ValueError(f"Pinned TSLib source changed: {relative}")
    for name in SUPPORTED_BASELINES:
        if f"models/{name}.py" not in expected:
            raise ValueError(f"Source manifest is missing the selected architecture {name}")
    return manifest


def fetch_tslib(root: str | Path = DEFAULT_TSLIB_ROOT) -> dict:
    """Fetch the fixed official archive, preserving upstream source and license.

    Existing source is verified rather than overwritten. Archive members are
    checked for path traversal before extraction. Failed staging directories are
    retained for diagnosis; no pre-existing directory is recursively removed.
    """
    root = Path(root).resolve()
    if root.exists():
        return verify_tslib(root)
    root.parent.mkdir(parents=True, exist_ok=True)
    response = requests.get(TSLIB_ARCHIVE_URL, timeout=(20, 180),
                            headers={"User-Agent": "ReMemTree-research/0.1"})
    response.raise_for_status()
    archive_bytes = response.content
    archive_hash = _digest(archive_bytes)
    stage = root.with_name(root.name + ".download-" + uuid.uuid4().hex[:10])
    stage.mkdir()
    source_hashes = {}
    prefix = f"Time-Series-Library-{TSLIB_COMMIT}"
    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
        for member in archive.infolist():
            parts = PurePosixPath(member.filename).parts
            if not parts or parts[0] != prefix or ".." in parts:
                raise ValueError("Unexpected path in official source archive")
            relative = Path(*parts[1:])
            if not parts[1:] or member.is_dir():
                continue
            target = (stage / relative).resolve()
            if not target.is_relative_to(stage.resolve()):
                raise ValueError("Archive member escaped staging directory")
            # Symbolic links are unnecessary and would change path semantics.
            if ((member.external_attr >> 16) & 0o170000) == 0o120000:
                raise ValueError("Unexpected symbolic link in source archive")
            content = archive.read(member)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
            if relative.suffix == ".py" or relative.name.lower().startswith("license"):
                source_hashes[relative.as_posix()] = _digest(content)
    manifest = {
        "repository": TSLIB_REPOSITORY, "commit": TSLIB_COMMIT,
        "archive_url": TSLIB_ARCHIVE_URL, "archive_sha256": archive_hash,
        "retrieved_utc": datetime.now(timezone.utc).isoformat(),
        "source_file_sha256": source_hashes,
        "models": list(SUPPORTED_BASELINES),
        "changes_to_upstream_source": "none",
        "protocol": PROTOCOL,
    }
    save_json(stage / SOURCE_MANIFEST, manifest)
    stage.rename(root)
    return verify_tslib(root)


def _official_model_class(name: str, root: Path):
    if name not in SUPPORTED_BASELINES:
        raise ValueError(f"Choose one of {SUPPORTED_BASELINES}, got {name!r}")
    # Upstream uses absolute imports such as `layers.Embed` and `utils.masking`.
    # Detect collisions instead of importing a same-named unrelated package.
    for key, module in list(sys.modules.items()):
        if key == "layers" or key.startswith("layers.") or key == "utils" or key.startswith("utils."):
            location = getattr(module, "__file__", None)
            if location and not Path(location).resolve().is_relative_to(root):
                raise RuntimeError(f"Module collision for {key}; run TSLib in a fresh Python process")
    root_text = str(root)
    if root_text not in sys.path:
        sys.path.insert(0, root_text)
    module_name = f"_rememtree_tslib_{TSLIB_COMMIT}_{name}"
    if module_name not in sys.modules:
        spec = importlib.util.spec_from_file_location(module_name, root / "models" / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        try:
            spec.loader.exec_module(module)
        except ModuleNotFoundError as exc:
            sys.modules.pop(module_name, None)
            if exc.name == "reformer_pytorch":
                raise ModuleNotFoundError(
                    "Pinned TSLib imports reformer_pytorch even for FullAttention. "
                    "Install reformer-pytorch==1.4.4; do not patch the official model."
                ) from exc
            raise
    return sys.modules[module_name].Model


def official_config(config: dict, p: int, name: str) -> dict:
    """Fully materialized upstream configuration saved with the checkpoint."""
    lookback = int(config.get("lookback", 32))
    if lookback < 2 or p < 1:
        raise ValueError("Invalid input dimensions")
    values = {
        "task_name": "long_term_forecast", "seq_len": lookback, "label_len": 0,
        "pred_len": 1, "enc_in": int(p), "dec_in": int(p), "c_out": int(p),
        "d_model": int(config.get("d_model", 32)), "n_heads": int(config.get("n_heads", 4)),
        "e_layers": int(config.get("e_layers", 2)), "d_layers": 1,
        "d_ff": int(config.get("d_ff", 64)), "dropout": float(config.get("dropout", .1)),
        "factor": int(config.get("factor", 1)), "activation": "gelu", "embed": "timeF",
        "freq": "h", "output_attention": False,
        "moving_avg": int(config.get("moving_avg", 25)), "top_k": int(config.get("top_k", 3)),
        "num_kernels": int(config.get("num_kernels", 4)), "individual": False,
    }
    if values["d_model"] % values["n_heads"]:
        raise ValueError("d_model must be divisible by n_heads")
    if values["moving_avg"] < 1 or values["moving_avg"] % 2 != 1:
        raise ValueError("DLinear moving_avg must be positive and odd")
    if name == "PatchTST" and lookback < 16:
        raise ValueError("The upstream default PatchTST patch length is 16; use lookback >= 16")
    if name == "TimesNet" and not 1 <= values["top_k"] <= (lookback + 1) // 2:
        raise ValueError("top_k must fit the available nonzero FFT frequencies")
    if name == "TimeMixer":
        # These are supported upstream configurations, not source patches.
        # The pinned DFT branch thresholds across the batch, while its conv
        # downsampler creates fresh, unregistered weights inside forward.
        # Neither branch meets this adapter's causal/reloadable protocol.
        values.update({
            "decomp_method": str(config.get("decomp_method", "moving_avg")),
            "down_sampling_method": str(config.get("down_sampling_method", "avg")),
            "down_sampling_layers": int(config.get("down_sampling_layers", 3)),
            "down_sampling_window": int(config.get("down_sampling_window", 2)),
            "channel_independence": int(config.get("channel_independence", 1)),
            "use_norm": int(config.get("use_norm", 1)),
        })
        if values["decomp_method"] != "moving_avg":
            raise ValueError("TimeMixer requires moving_avg: pinned DFT decomposition mixes batch origins")
        if values["down_sampling_method"] not in {"avg", "max"}:
            raise ValueError("TimeMixer requires avg/max pooling: pinned conv creates unregistered forward weights")
        if values["down_sampling_layers"] < 1 or values["down_sampling_window"] < 2:
            raise ValueError("TimeMixer needs at least one downsampling layer and window >= 2")
        coarse_length = lookback // values["down_sampling_window"] ** values["down_sampling_layers"]
        if coarse_length < 2:
            raise ValueError("TimeMixer coarsest scale needs >= 2 samples; reduce down_sampling_layers or increase lookback")
        if values["channel_independence"] not in {0, 1} or values["use_norm"] not in {0, 1}:
            raise ValueError("TimeMixer channel_independence and use_norm must be 0 or 1")
    return values


class TSLibBaseline(nn.Module):
    """Thin shape adapter around an unmodified upstream `Model` class."""

    def __init__(self, model_config: dict, source_root: str | Path = DEFAULT_TSLIB_ROOT):
        super().__init__()
        root = Path(source_root).resolve()
        self.source_manifest = verify_tslib(root)
        if model_config.get("upstream_commit") != TSLIB_COMMIT:
            raise ValueError("Checkpoint requires another upstream commit")
        self.model_config = dict(model_config)
        self.baseline_name = model_config["model_name"]
        self.lookback = int(model_config["lookback"])
        self.p = int(model_config["p"])
        self.horizon = int(model_config["horizon"])
        cfg = model_config["official_config"]
        if cfg["pred_len"] != 1 or cfg["seq_len"] != self.lookback or cfg["enc_in"] != self.p:
            raise ValueError("Checkpoint shape metadata is inconsistent")
        model_class = _official_model_class(self.baseline_name, root)
        self.network = model_class(SimpleNamespace(**cfg))

    def forward(self, sequence: torch.Tensor) -> torch.Tensor:
        if sequence.ndim != 3 or tuple(sequence.shape[1:]) != (self.lookback, self.p):
            raise ValueError(f"Expected [batch,{self.lookback},{self.p}] chronological inputs")
        result = self.network(sequence, None, None, None)
        if isinstance(result, tuple):
            result = result[0]
        if result.shape != (sequence.shape[0], 1, self.p):
            raise ValueError(f"Unexpected upstream output shape: {tuple(result.shape)}")
        return result[:, 0, :]


def segment_sequences(segment) -> np.ndarray:
    """Undo only x's 1/sqrt(L) factor and reverse lag order; retain y scaling."""
    lookback, p = segment.lookback, segment.y.shape[1]
    flat = segment.inputs()[:segment.n_origins]
    sequence = flat.reshape(len(flat), lookback, p)[:, ::-1, :] * math.sqrt(lookback)
    return np.ascontiguousarray(sequence, dtype=np.float32)


def build_baseline(config: dict, p: int) -> TSLibBaseline:
    name = config.get("baseline", config.get("baseline_name", "DLinear"))
    root = Path(config.get("tslib_root", DEFAULT_TSLIB_ROOT))
    upstream = official_config(config, p, name)
    model_config = {
        "model_type": "tslib_baseline", "model_name": name, "p": int(p),
        "lookback": int(config.get("lookback", 32)), "horizon": int(config["horizon"]),
        "upstream_commit": TSLIB_COMMIT, "official_config": upstream,
        "protocol": baseline_protocol(config),
    }
    if baseline_selection_metric(config)!='model_scale':
        model_config['selection_metric']=baseline_selection_metric(config)
    if baseline_selection_metric(config)=='validation_minimax_mse_mae':
        model_config['selection_normalizers']=baseline_selection_normalizers(config)
    return TSLibBaseline(model_config, root)


def _validate_minimax_checkpoint(payload: dict) -> None:
    """Bind new selection metadata while preserving the legacy load path."""
    metric='validation_minimax_mse_mae'
    config=payload.get('training_config',{})
    model_config=payload.get('model_config',{})
    if (not any(item.get('selection_metric')==metric for item in (payload,config,model_config))
            and 'selection_normalizers' not in payload):
        return
    if any(item.get('selection_metric')!=metric for item in (payload,config,model_config)):
        raise ValueError('Minimax checkpoint selection identities disagree')
    normalizers=baseline_selection_normalizers(config)
    expected_protocol=baseline_protocol(config)
    if any(item.get('selection_normalizers')!=normalizers for item in (payload,config,model_config)):
        raise ValueError('Minimax checkpoint normalizers disagree')
    if config.get('protocol')!=expected_protocol or model_config.get('protocol')!=expected_protocol:
        raise ValueError('Minimax checkpoint protocol disagrees with its fixed scales')
    mse,mae=payload.get('val_standardized_mse'),payload.get('val_standardized_mae')
    score=validation_minimax_score(mse,mae,normalizers)
    for key,expected in (('val_selection_mse',mse),('best_val_selection_mse',mse),
                         ('val_selection_score',score),('best_val_selection_score',score)):
        actual=payload.get(key)
        if (isinstance(actual,bool) or not isinstance(actual,(int,float)) or not math.isfinite(actual)
                or not math.isclose(actual,expected,rel_tol=1e-12,abs_tol=1e-14)):
            raise ValueError(f'Minimax checkpoint selected metric mismatch: {key}')


def checkpoint_load_baseline(path, device="cpu", source_root=None):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    _validate_minimax_checkpoint(payload)
    model_config = payload["model_config"]
    if model_config.get("model_type") != "tslib_baseline":
        raise ValueError("Not a TSLib baseline checkpoint")
    model = TSLibBaseline(model_config, source_root or DEFAULT_TSLIB_ROOT)
    if payload["upstream_source"]["archive_sha256"] != model.source_manifest["archive_sha256"]:
        raise ValueError("Upstream archive identity differs from training")
    model.load_state_dict(payload["state_dict"], strict=True)
    model.to(device).eval()
    return model, payload


def predict_baseline(model: TSLibBaseline, segment, batchsize: int = 128) -> np.ndarray:
    if batchsize < 1:
        raise ValueError("batchsize must be positive")
    if segment.lookback != model.lookback or segment.horizon != model.horizon or segment.y.shape[1] != model.p:
        raise ValueError("Prediction segment does not match the trained input/target definition")
    # Upstream TimesNet selects FFT periods using a mean across the batch.
    # Grouping consecutive validation/test windows would let later observations
    # alter an earlier prediction. Single-origin batches preserve online causality
    # while leaving the official architecture/source unchanged.
    if model.baseline_name == "TimesNet":
        batchsize = 1
    x = segment_sequences(segment)
    device = next(model.parameters()).device
    model.eval()
    result = np.empty((len(x), model.p), dtype=np.float64)
    with torch.inference_mode():
        for start in range(0, len(x), batchsize):
            stop = min(start + batchsize, len(x))
            prediction = model(torch.as_tensor(x[start:stop], device=device))
            if not torch.isfinite(prediction).all():
                raise FloatingPointError("Nonfinite upstream baseline prediction")
            result[start:stop] = prediction.cpu().numpy()
    return result


def baseline_supervised_mse(prediction, target, label_mask=None):
    """Mean error over observed coordinates; missing targets are never truth.

    Empty batches contribute differentiable zero, with any explicit L2 kept
    separate by train_baseline. The all-observed reduction is unchanged.
    """
    if prediction.shape!=target.shape:
        raise ValueError('Prediction and target shapes differ')
    if label_mask is not None:
        if label_mask.shape!=target.shape or label_mask.dtype!=torch.bool:
            raise ValueError('Training label_mask must be boolean and match targets')
        if not bool(label_mask.all()):
            if not bool(label_mask.any()):
                return prediction.reshape(-1)[:0].sum()
            return (prediction[label_mask]-target[label_mask]).square().mean()
    return (prediction-target).square().mean()


def train_baseline(config: dict, output) -> Path:
    """Train on train only, select on validation, save and independently reload.

    No test prediction or test-based hyperparameter selection occurs here.
    Equal optimizer steps do not imply equal training tokens or compute; those
    counts and parameter totals are recorded explicitly for honest comparison.
    """
    selection_metric=baseline_selection_metric(config)
    minimax=selection_metric=='validation_minimax_mse_mae'
    normalizers=baseline_selection_normalizers(config)
    protocol=baseline_protocol(config)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / "checkpoint.pt"
    if checkpoint.exists():
        raise FileExistsError(f"Refusing to overwrite trained checkpoint: {output}")
    rngs = seed_everything(int(config["seed"]), bool(config.get("debug", True)), int(config.get("threads", 1)))
    root = Path(config.get("tslib_root", DEFAULT_TSLIB_ROOT))
    source_manifest = verify_tslib(root)
    segments, scaler, data_info = load_dataset(
        config["dataset"], config.get("data_root", "data"), config.get("lookback", 32),
        config["horizon"], config.get("clip", 3.0), config.get("max_channels"),
        config.get("split", "ratio"),
    )
    train_segment, validation_segment = segments["train"], segments["val"]
    require_observed_heldout(validation_segment)
    require_observed_heldout(segments['test'])
    model = build_baseline(config, data_info["p"])
    device = config.get("device", "cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    x = torch.as_tensor(segment_sequences(train_segment), device=device)
    y = torch.as_tensor(train_segment.y[train_segment.horizon:], dtype=torch.float32, device=device)
    label_mask=training_label_mask(train_segment)
    target_mask=None if label_mask is None else torch.as_tensor(label_mask,dtype=torch.bool,device=device)
    missing_info={} if label_mask is None else {'missing_label_training':{
        'mask_alignment':'actual observation at origin + horizon; input imputation is not a label',
        'missing_target_coordinates':int((~label_mask).sum()),
        'all_missing_target_vectors':int((~label_mask.any(-1)).sum()),
        'loss_normalization':'mean squared error over all observed target coordinates in the batch',
        'all_missing_batch':'differentiable zero supervised loss; explicit L2 and optimizer state can still update parameters'}}
    sampled_empty_vectors=0
    sampled_empty_batches=0
    sampled_missing_coordinates=0
    batchsize = int(config.get("baseline_batch_size", config.get("batch_size", 64)))
    steps, check_every = int(config.get("steps", 400)), int(config.get("validate_every", 50))
    if steps < 1 or check_every < 1 or batchsize < 1:
        raise ValueError("steps, validate_every and batch size must be positive")
    optimizer = torch.optim.Adam(model.parameters(), lr=config.get("lr", 1e-3),
                                 betas=(.9, .999), eps=1e-8)
    # Upstream models conventionally use MSE. Optional explicit L2 is separate
    # from ReMemTree's sum-over-channels objective, and is never silently added.
    baseline_l2 = float(config.get("baseline_l2", 0.0))
    if baseline_l2 < 0:
        raise ValueError("baseline_l2 must be nonnegative")
    effective_config = dict(config)
    effective_config.update({"baseline": model.baseline_name, "baseline_batch_size": batchsize,
                             "baseline_l2": baseline_l2, "protocol": protocol})
    if minimax:
        effective_config['selection_normalizers']=dict(normalizers)
    save_json(output / "config.json", effective_config)
    save_json(output / "data_manifest.json", data_info)
    save_json(output / "environment.json", environment())
    save_json(output / "upstream_source.json", source_manifest)
    log_fields=["step", "epoch", "train_loss", "train_mse", "val_mse", "lr", "grad_norm", "seconds"]
    if selection_metric!='model_scale':
        log_fields.append('val_selection_mse')
    if minimax:
        log_fields.extend(['val_standardized_mse','val_standardized_mae','val_selection_score'])
    logger = CSVLogger(output / "train_log.csv", log_fields)
    best, best_step = float("inf"), 0
    best_model_mse=float('inf')
    best_selection_mse=float('inf')
    best_minimax_info={}
    started = time.perf_counter()
    try:
        for step in range(1, steps + 1):
            model.train()
            sampled = rngs[1].integers(0, len(x), size=batchsize)
            indices = torch.as_tensor(sampled, device=device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autograd.set_detect_anomaly(bool(config.get("debug", True))):
                prediction = model(x[indices])
                scored_mask=None if target_mask is None else target_mask[indices]
                mse = baseline_supervised_mse(prediction,y[indices],scored_mask)
                if scored_mask is not None:
                    nonempty=scored_mask.any(-1)
                    sampled_missing_coordinates+=int((~scored_mask).sum().item())
                    sampled_empty_vectors+=int((~nonempty).sum().item())
                    sampled_empty_batches+=int(not bool(nonempty.any()))
                loss = mse
                if baseline_l2:
                    loss = loss + baseline_l2 * sum(parameter.square().sum() for parameter in model.parameters())
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite baseline training loss")
                loss.backward()
                gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
                if not all(torch.isfinite(gradient).all() for gradient in gradients):
                    raise FloatingPointError("Nonfinite baseline gradient")
                grad_norm = float(torch.sqrt(sum(gradient.square().sum() for gradient in gradients)).detach().cpu())
                optimizer.step()
            row = {"step": step, "epoch": step * batchsize / len(x),
                   "train_loss": float(loss.detach().cpu()), "train_mse": float(mse.detach().cpu()),
                   "lr": optimizer.param_groups[0]["lr"], "grad_norm": grad_norm,
                   "seconds": time.perf_counter() - started}
            if step == 1 or step % check_every == 0 or step == steps:
                validation_prediction = predict_baseline(model, validation_segment,
                                                         int(config.get("eval_batch_size", 128)))
                validation_mse = float(np.mean((validation_prediction - validation_segment.y[validation_segment.horizon:]) ** 2))
                row["val_mse"] = validation_mse
                validation_selection_mse=validation_mse
                if selection_metric!='model_scale':
                    unbounded_truth=(validation_segment.raw[validation_segment.horizon:]-scaler.mean)/scaler.std
                    validation_selection_mse=float(np.mean((validation_prediction*math.sqrt(model.p)-unbounded_truth)**2))
                    if not math.isfinite(validation_selection_mse):
                        raise FloatingPointError('Nonfinite baseline validation selection score')
                    row['val_selection_mse']=validation_selection_mse
                validation_selection_score=validation_selection_mse
                minimax_info={}
                if minimax:
                    validation_mae=float(np.mean(np.abs(validation_prediction*math.sqrt(model.p)-unbounded_truth)))
                    validation_selection_score=validation_minimax_score(validation_selection_mse,validation_mae,normalizers)
                    minimax_info={'val_standardized_mse':validation_selection_mse,
                                  'val_standardized_mae':validation_mae,
                                  'val_selection_score':validation_selection_score}
                    row.update(minimax_info)
                progress={"model": model.baseline_name, "step": step,
                          "train_loss": row["train_loss"], "val_mse": validation_mse,
                          "seconds": row["seconds"]}
                if selection_metric!='model_scale':
                    progress['val_selection_mse']=validation_selection_mse
                progress.update(minimax_info)
                print(json.dumps(progress), flush=True)
                if validation_selection_score < best:
                    best, best_model_mse, best_step = validation_selection_score, validation_mse, step
                    best_selection_mse=validation_selection_mse
                    best_minimax_info=({**minimax_info,'best_val_selection_score':best,
                                       'selection_normalizers':dict(normalizers)} if minimax else {})
                    payload = {
                        "format_version": 1, "model_config": model.model_config,
                        "state_dict": {key: value.detach().cpu().clone() for key, value in model.state_dict().items()},
                        "training_config": effective_config, "data_manifest": data_info,
                        "best_step": step, "val_mse": validation_mse,
                        "upstream_source": source_manifest, "optimizer_state_dict": optimizer.state_dict(),
                        "rng_torch": torch.random.get_rng_state(),
                        "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                        "rng_window_json": json.dumps(rngs[1].bit_generator.state),
                        "environment": environment(),**missing_info,
                        **({'selection_metric':selection_metric,'val_selection_mse':validation_selection_mse,
                            'best_val_selection_mse':best_selection_mse} if selection_metric!='model_scale' else {}),
                        **best_minimax_info,
                    }
                    torch.save(payload, checkpoint)
            logger.write(row)
    finally:
        logger.close()
    # Reconstruct two fresh modules from disk; a stale in-memory last step is
    # never substituted for the validation-selected checkpoint.
    first, _ = checkpoint_load_baseline(checkpoint, device, root)
    second, _ = checkpoint_load_baseline(checkpoint, device, root)
    a = predict_baseline(first, validation_segment, int(config.get("eval_batch_size", 128)))
    b = predict_baseline(second, validation_segment, int(config.get("eval_batch_size", 128)))
    delta = float(np.max(np.abs(a - b), initial=0))
    if not np.array_equal(a, b):
        raise AssertionError("Same-device baseline checkpoint reload is not identical")
    save_json(output / "reload_check.json", {
        "passed": True, "max_abs_diff": delta, "rtol": 0, "atol": 0,
        "checkpoint_sha256": sha256(checkpoint), "verified_on": "validation; test reload is separate",
        "best_step": best_step, "upstream_commit": TSLIB_COMMIT,
        **({'predictions_checked':len(a)} if minimax else {}),
    })
    save_json(output / "training_summary.json", {
        "model": model.baseline_name, "best_val_mse_model_scale": best_model_mse, "best_step": best_step,
        "total_steps": steps, "training_seconds": time.perf_counter() - started,
        "checkpoint_sha256": sha256(checkpoint), "parameters": sum(p.numel() for p in model.parameters()),
        "training_examples_presented": steps * batchsize,
        "training_input_values_presented": steps * batchsize * model.lookback * model.p,
        "criterion": ("observed-coordinate MSE + explicit baseline_l2 * parameter square sum" if label_mask is not None
                      else "per-coordinate MSE + explicit baseline_l2 * parameter square sum"),
        "baseline_l2": baseline_l2, "upstream_commit": TSLIB_COMMIT,
        "evaluation_batch_size": 1 if model.baseline_name == "TimesNet" else int(config.get("eval_batch_size", 128)),
        "protocol": protocol,**missing_info,
        **({'selection_metric':selection_metric,'best_val_selection_mse':best_selection_mse}
           if selection_metric!='model_scale' else {}),
        **best_minimax_info,
        **({'sampled_all_missing_target_vectors':sampled_empty_vectors,
            'sampled_all_missing_batches':sampled_empty_batches,
            'sampled_missing_target_coordinates':sampled_missing_coordinates} if label_mask is not None else {}),
    })
    return checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--baseline", choices=SUPPORTED_BASELINES)
    args = parser.parse_args()
    import yaml
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.baseline:
        config["baseline"] = args.baseline
    train_baseline(config, args.output)


if __name__ == "__main__":
    main()

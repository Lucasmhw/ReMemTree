"""The frozen-parameter, shared-weight ReMemTree predictor.

Exact formulas follow manual chapter 3 (feature, psd, alpha, state, readout).
This module trains a dense output correction; sparse deployment is implemented
by executor.py. The default contrast model has no mean-direction head. The
explicit complete-basis extension adds a mean root. Neither updates weights online.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from .tree import make_tree


@dataclass(frozen=True)
class ModelConfig:
    p: int
    lookback: int = 32
    feature_dim: int = 8
    state_dim: int = 32
    kappa: float = 0.5
    alpha_min: float = 0.05
    alpha_max: float = 0.5
    v_max: float = 1.0
    r_y: float = 3.0
    r_b: float = 3.0
    r_c: float = 6.0
    basis: str = "contrast"
    encoder_init: str = "legacy"
    readout_mode: str = "shared"
    base_mode: str = "level"
    readout_gain_mode: str = "none"

    def __post_init__(self) -> None:
        for name in ("p", "lookback", "feature_dim", "state_dim"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.p < 2:
            raise ValueError("Strict ReMemTree requires p >= 2")
        if self.basis not in {"contrast", "complete"}:
            raise ValueError("basis must be 'contrast' or 'complete'")
        if self.encoder_init not in {"legacy", "unit_norm"}:
            raise ValueError("encoder_init must be 'legacy' or 'unit_norm'")
        if self.readout_mode not in {"shared", "directional"}:
            raise ValueError("readout_mode must be 'shared' or 'directional'")
        if self.readout_gain_mode not in {"none", "directional"}:
            raise ValueError("readout_gain_mode must be 'none' or 'directional'")
        if self.base_mode not in {"level", "persistence_delta", "persistence_prior"}:
            raise ValueError("base_mode must be level, persistence_delta or persistence_prior")
        if not 0 < self.kappa < 1:
            raise ValueError("kappa must be in (0,1)")
        if not 0 < self.alpha_min < self.alpha_max <= 1:
            raise ValueError("Require 0 < alpha_min < alpha_max <= 1")
        if not all(math.isfinite(v) and v > 0 for v in (self.v_max, self.r_y, self.r_b, self.r_c)):
            raise ValueError("Amplitude constants must be finite and positive")
        if self.r_c > self.r_y + self.r_b:
            raise ValueError("Theory requires r_c <= r_y + r_b")

    @property
    def input_dim(self) -> int:
        return self.p * self.lookback

    @property
    def model_name(self) -> str:
        return "ReMemTree-FullBasis" if self.basis == "complete" else "ReMemTree"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ReMemTree(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.tree = make_tree(cfg.p, cfg.basis)
        ds, df, dx = cfg.state_dim, cfg.feature_dim, cfg.input_dim
        self.W_f = nn.Parameter(torch.empty(df, dx))
        self.b_f = nn.Parameter(torch.zeros(df))
        self.W_e = nn.Parameter(torch.empty(ds, df))
        self.V_e = nn.Parameter(torch.empty(ds, 2))
        self.b_e = nn.Parameter(torch.zeros(ds))
        self.U = nn.Parameter(torch.empty(ds, ds))
        # Default shapes and RNG call order are retained for old checkpoints.
        directional = cfg.readout_mode == "directional"
        self.bar_v = nn.Parameter(torch.empty((self.tree.N, ds) if directional else (ds,)))
        self.a_f = nn.Parameter(torch.empty((self.tree.N, df) if directional else (df,)))
        self.a_xi = nn.Parameter(torch.empty(2))
        self.beta_h = nn.Parameter(torch.zeros((self.tree.N,) if directional else ()))
        self.gamma = nn.Parameter(torch.zeros(self.tree.max_depth + 1))
        self.register_buffer("base_weight", torch.zeros(cfg.p, dx + 1))
        # No buffer and no additional RNG draw in the historical default mode.
        # Gains are fitted offline, then fixed during every deployment update.
        if cfg.readout_gain_mode == "directional":
            self.register_buffer("readout_gain", torch.ones(self.tree.N))
        self.register_buffer("node_codes", torch.tensor(self.tree.node_codes.copy(), dtype=torch.get_default_dtype()))
        self.register_buffer("node_depths", torch.tensor(self.tree.depth.copy(), dtype=torch.long))
        self.register_buffer("node_ids", torch.arange(self.tree.N, dtype=torch.long))
        boundaries = np.stack((self.tree.start, self.tree.mid, self.tree.stop), axis=-1)
        weights = np.stack((self.tree.left_weight,
                            self.tree.right_weight - self.tree.left_weight,
                            -self.tree.right_weight), axis=-1)
        self.register_buffer("synthesis_index", torch.tensor(boundaries.reshape(-1).copy(), dtype=torch.long))
        self.register_buffer("synthesis_weight", torch.tensor(weights.copy(), dtype=torch.get_default_dtype()))
        self.reset_parameters()

    def _apply(self, fn, recurse=True):
        result = super()._apply(fn, recurse=recurse)
        # Structural constants must be rebuilt from their definitions on a dtype
        # conversion. Casting an already rounded float32 Haar coefficient to
        # float64 would keep the float32 rounding and violate float64 adjoint
        # equivalence. Parameter values themselves retain ordinary torch casting.
        self.node_codes = torch.as_tensor(self.tree.node_codes.copy(),
                                          device=self.base_weight.device,
                                          dtype=self.base_weight.dtype)
        weights = np.stack((self.tree.left_weight,
                            self.tree.right_weight - self.tree.left_weight,
                            -self.tree.right_weight), axis=-1)
        self.synthesis_weight = torch.as_tensor(weights.copy(),
                                                device=self.base_weight.device,
                                                dtype=self.base_weight.dtype)
        return result

    def reset_parameters(self) -> None:
        """Nonzero U is essential: the derivative of UU^T at U=0 vanishes."""
        with torch.no_grad():
            for value in (self.W_f, self.W_e, self.V_e, self.U):
                value.normal_(0, 1 / math.sqrt(value.shape[-1]))
            for value in (self.bar_v, self.a_f, self.a_xi):
                # Independent readout rows use the same per-row distribution
                # as the legacy vector. The default draws are exactly unchanged.
                value.normal_(0, 1 / math.sqrt(value.shape[-1]))
            for value in (self.b_f, self.b_e, self.beta_h, self.gamma):
                value.zero_()
            if self.cfg.encoder_init == "unit_norm":
                # Inputs already include 1/sqrt(p*lookback) normalization.
                # This is an initialization gain, never a forward-time scale.
                self.W_f.mul_(math.sqrt(self.cfg.input_dim))

    def zero_readout(self) -> None:
        """Optional residual-training start: initially predict the ridge only.

        U and the state/feature parameters remain nonzero. The supervised first
        step trains readout weights; gradients through the zero readout to the
        state/encoder are initially zero. Explicit L2 can still affect them.
        Later steps open this gradient path as readout weights become nonzero.
        This is an initialization option, never called during checkpoint load.
        """
        with torch.no_grad():
            for value in (self.bar_v, self.a_f, self.a_xi, self.beta_h):
                value.zero_()

    @property
    def amplitude(self) -> float:
        return self.cfg.r_c / math.sqrt(self.tree.N)

    def effective_parameters(self) -> tuple[Tensor, Tensor, Tensor]:
        a_s = self.cfg.kappa * (self.U @ self.U.T) / (1 + self.U.square().sum())
        if self.cfg.readout_mode == "shared":
            v = self.cfg.v_max * self.bar_v / torch.sqrt(1 + self.bar_v.square().sum())
        else:
            v = self.cfg.v_max * self.bar_v / torch.sqrt(1 + self.bar_v.square().sum(-1, keepdim=True))
        alpha = self.cfg.alpha_min + (self.cfg.alpha_max - self.cfg.alpha_min) * self.gamma.sigmoid()
        return a_s, v, alpha

    def set_base(self, weight: np.ndarray | Tensor) -> None:
        """Install the final reference matrix, including any folded anchor.

        base_mode records its training provenance. Both modes execute the same
        matrix multiplication and radial projection; there is no runtime skip
        connection, extra history, extra parameters or extra inference work.
        """
        value = torch.as_tensor(weight, dtype=self.base_weight.dtype, device=self.base_weight.device)
        if value.shape != self.base_weight.shape or not torch.isfinite(value).all():
            raise ValueError(f"Base weights must be finite with shape {tuple(self.base_weight.shape)}")
        with torch.no_grad():
            self.base_weight.copy_(value)

    def base(self, x: Tensor) -> Tensor:
        output = x @ self.base_weight[:, :-1].T + self.base_weight[:, -1]
        scale = torch.clamp(torch.linalg.vector_norm(output, dim=-1, keepdim=True) / self.cfg.r_b, min=1.0)
        return output / scale

    def set_readout_gain(self, gain: np.ndarray | Tensor) -> None:
        """Install fixed post-tanh direction gains, never learned online."""
        if self.cfg.readout_gain_mode != "directional":
            raise ValueError("Direction gains require readout_gain_mode='directional'")
        raw = torch.as_tensor(gain, device=self.readout_gain.device)
        if (raw.shape != (self.tree.N,) or raw.is_complex() or not torch.isfinite(raw).all()
                or torch.any(raw < 0) or torch.any(raw > 1)):
            raise ValueError("Direction gains must be a finite vector in [0,1] of length N")
        value = raw.to(dtype=self.readout_gain.dtype)
        with torch.no_grad():
            self.readout_gain.copy_(value)

    def encode(self, x: Tensor) -> Tensor:
        return torch.tanh(x @ self.W_f.T + self.b_f)

    def _ids(self, node_ids: Tensor | list[int] | np.ndarray | None) -> Tensor:
        if node_ids is None:
            return self.node_ids
        ids = torch.as_tensor(node_ids, dtype=torch.long, device=self.node_ids.device)
        if ids.ndim != 1:
            raise ValueError("node_ids must be one dimensional")
        if torch.any(ids < 0) or torch.any(ids >= self.tree.N):
            raise ValueError("node_ids must be valid zero-based IDs")
        return ids

    def _update(self, states: Tensor, features: Tensor, ids: Tensor,
                a_s: Tensor, alpha_layer: Tensor) -> Tensor:
        alpha = alpha_layer[self.node_depths[ids]][:, None]
        drive = (features @ self.W_e.T).unsqueeze(-2) + self.node_codes[ids] @ self.V_e.T + self.b_e
        return (1 - alpha) * states + alpha * torch.tanh(states @ a_s.T + drive)

    def update(self, states: Tensor, features: Tensor,
               node_ids: Tensor | list[int] | np.ndarray | None = None) -> Tensor:
        """[...,n,ds] and [...,df] -> [...,n,ds]; one common new feature."""
        ids = self._ids(node_ids)
        if states.shape[-2:] != (len(ids), self.cfg.state_dim):
            raise ValueError("states must end in [len(node_ids),state_dim]")
        a_s, _, alpha = self.effective_parameters()
        return self._update(states, features, ids, a_s, alpha)

    def _readout(self, states: Tensor, features: Tensor, ids: Tensor, v: Tensor) -> Tensor:
        if self.cfg.readout_mode == "shared":
            argument = (states @ v + (features @ self.a_f).unsqueeze(-1)
                        + self.node_codes[ids] @ self.a_xi + self.beta_h)
        else:
            # Each fixed orthogonal direction can learn a different bounded
            # residual map. The state transition, basis and amplitude are shared.
            argument = ((states * v[ids]).sum(-1) + features @ self.a_f[ids].T
                        + self.node_codes[ids] @ self.a_xi + self.beta_h[ids])
        output = self.amplitude * torch.tanh(argument)
        if self.cfg.readout_gain_mode == "directional":
            output = output * self.readout_gain[ids]
        return output

    def readout(self, states: Tensor, features: Tensor,
                node_ids: Tensor | list[int] | np.ndarray | None = None) -> Tensor:
        """[...,n,ds] and [...,df] -> [...,n] actual direction coefficients."""
        ids = self._ids(node_ids)
        if states.shape[-2:] != (len(ids), self.cfg.state_dim):
            raise ValueError("states must end in [len(node_ids),state_dim]")
        _, v, _ = self.effective_parameters()
        return self._readout(states, features, ids, v)

    def reconstruct(self, coefficients: Tensor) -> Tensor:
        """Differentiable O(p) contrast synthesis, with no dense basis buffer."""
        shape = coefficients.shape[:-1]
        values = (coefficients.unsqueeze(-1) * self.synthesis_weight).reshape(*shape, -1)
        index = self.synthesis_index.expand_as(values)
        difference = coefficients.new_zeros(shape + (self.cfg.p + 1,)).scatter_add(-1, index, values)
        return difference.cumsum(dim=-1)[..., :-1]

    def forward_window(self, x_seq: Tensor, burn_in: int = 0) -> Tensor:
        """Zero-reset dense training windows; burn-in keeps its gradient path.

        Input [batch,time,p*lookback]; output [batch,time-burn_in,p]. Every
        window starts from zero. The entire window, including burn-in, is
        unrolled without detaching states. No teacher pseudolabel is used.
        """
        if x_seq.ndim != 3 or x_seq.shape[-1] != self.cfg.input_dim:
            raise ValueError("Expected [batch,time,p*lookback] input")
        if not 0 <= burn_in < x_seq.shape[1]:
            raise ValueError("burn_in must leave at least one scored time point")
        features = self.encode(x_seq)
        bases = self.base(x_seq[:, burn_in:])
        states = x_seq.new_zeros((x_seq.shape[0], self.tree.N, self.cfg.state_dim))
        a_s, v, alpha = self.effective_parameters()
        corrections = []
        for t in range(x_seq.shape[1]):
            states = self._update(states, features[:, t], self.node_ids, a_s, alpha)
            if t >= burn_in:
                coefficients = self._readout(states, features[:, t], self.node_ids, v)
                corrections.append(self.reconstruct(coefficients))
        return bases + torch.stack(corrections, dim=1)

    def forward(self, x_seq: Tensor, burn_in: int = 0) -> Tensor:
        return self.forward_window(x_seq, burn_in)

    def free_parameter_penalty(self) -> Tensor:
        """Squared vector norm of free neural parameters; base is a buffer."""
        return sum(parameter.square().sum() for parameter in self.parameters())

    def export_numpy(self) -> "FrozenModel":
        """Detached immutable float64 effective weights; no Adam state or U."""
        a_s, v, alpha = self.effective_parameters()
        tensors = {name: getattr(self, name) for name in
                   ("W_f", "b_f", "W_e", "V_e", "b_e", "a_f", "a_xi", "beta_h", "base_weight")}
        tensors.update(A_s=a_s, v=v, alpha=alpha)
        if self.cfg.readout_gain_mode == "directional":
            tensors["readout_gain"] = self.readout_gain
        weights = {name: tensor.detach().cpu().double().numpy().copy()
                   for name, tensor in tensors.items()}
        return FrozenModel(self.cfg, weights)


class FrozenModel:
    """Deterministic float64 CPU deployment core with fixed effective weights.

    Float64 is not a certified real-arithmetic implementation. Returned
    recovery certificates below are mathematical bounds, not interval-verified
    floating-point error bounds. Their numerical checks use explicit tolerance.
    """
    def __init__(self, cfg: ModelConfig, weights: dict[str, np.ndarray]):
        self.cfg, self.tree = cfg, make_tree(cfg.p, cfg.basis)
        self.weights = {}
        for name, value in weights.items():
            array = np.asarray(value, dtype=np.float64).copy()
            if not np.isfinite(array).all():
                raise ValueError(f"Nonfinite frozen parameter {name}")
            array.setflags(write=False)
            self.weights[name] = array
            setattr(self, name, array)
        if cfg.readout_gain_mode == "directional":
            if ("readout_gain" not in self.weights or self.readout_gain.shape != (self.tree.N,)
                    or np.any(self.readout_gain < 0) or np.any(self.readout_gain > 1)):
                raise ValueError("Frozen direction gains must be a finite [0,1] vector of length N")
        elif "readout_gain" in self.weights:
            raise ValueError("Unexpected gain array in the historical no-gain mode")
        self.amplitude = cfg.r_c / math.sqrt(self.tree.N)
        self.rho = 1 - self.alpha[self.tree.depths] * (1 - cfg.kappa)
        self.rho.setflags(write=False)
        self.state_radius = math.sqrt(cfg.state_dim)
        if cfg.readout_gain_mode == "directional":
            self.readout_lipschitz = float(np.max(self.readout_lipschitz_by_node))
        elif cfg.readout_mode == "shared":
            # Preserve the legacy reduction, including its floating-point order.
            self.readout_lipschitz = self.amplitude * float(np.linalg.norm(self.v))
        else:
            self.readout_lipschitz = self.amplitude * float(np.max(np.linalg.norm(self.v, axis=-1)))

    @property
    def readout_lipschitz_by_node(self) -> np.ndarray:
        """State sensitivity per direction; generated on demand, not stored.

        Since tanh is 1-Lipschitz, |h_i(s)-h_i(s')| is at most
        amplitude*||v_i||_2*||s-s'||_2 at a fixed current feature. The public
        scalar readout_lipschitz is their maximum for legacy executor bounds.
        """
        norms = (np.linalg.norm(self.v) if self.cfg.readout_mode == "shared"
                 else np.linalg.norm(self.v, axis=-1))
        bounds = np.broadcast_to(self.amplitude * norms, (self.tree.N,)).copy()
        if self.cfg.readout_gain_mode == "directional":
            bounds *= self.readout_gain
        return bounds

    def encode(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        return np.tanh(x @ self.W_f.T + self.b_f)

    def base(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        output = x @ self.base_weight[:, :-1].T + self.base_weight[:, -1]
        return output / np.maximum(1, np.linalg.norm(output, axis=-1, keepdims=True) / self.cfg.r_b)

    def update(self, states: np.ndarray, features: np.ndarray,
               node_ids: np.ndarray | list[int] | None = None) -> np.ndarray:
        ids = np.arange(self.tree.N) if node_ids is None else np.asarray(node_ids, dtype=np.int64)
        states, features = np.asarray(states, dtype=np.float64), np.asarray(features, dtype=np.float64)
        if ids.ndim != 1 or np.any(ids < 0) or np.any(ids >= self.tree.N):
            raise ValueError("node_ids must be valid zero-based IDs")
        if states.shape[-2:] != (len(ids), self.cfg.state_dim):
            raise ValueError("states must end in [len(node_ids),state_dim]")
        alpha = self.alpha[self.tree.depths[ids]][:, None]
        drive = np.expand_dims(features @ self.W_e.T, -2) + self.tree.node_codes[ids] @ self.V_e.T + self.b_e
        return (1 - alpha) * states + alpha * np.tanh(states @ self.A_s.T + drive)

    def readout(self, states: np.ndarray, features: np.ndarray,
                node_ids: np.ndarray | list[int] | None = None) -> np.ndarray:
        ids = np.arange(self.tree.N) if node_ids is None else np.asarray(node_ids, dtype=np.int64)
        states, features = np.asarray(states, dtype=np.float64), np.asarray(features, dtype=np.float64)
        if ids.ndim != 1 or np.any(ids < 0) or np.any(ids >= self.tree.N):
            raise ValueError("node_ids must be valid zero-based IDs")
        if states.shape[-2:] != (len(ids), self.cfg.state_dim):
            raise ValueError("states must end in [len(node_ids),state_dim]")
        if self.cfg.readout_mode == "shared":
            argument = states @ self.v + np.expand_dims(features @ self.a_f, -1) + self.tree.node_codes[ids] @ self.a_xi + self.beta_h
        else:
            argument = ((states * self.v[ids]).sum(-1) + features @ self.a_f[ids].T
                        + self.tree.node_codes[ids] @ self.a_xi + self.beta_h[ids])
        output = self.amplitude * np.tanh(argument)
        if self.cfg.readout_gain_mode == "directional":
            output = output * self.readout_gain[ids]
        return output

    def cost_model(self) -> dict[str, int | str]:
        """Conservative serial operation units, NOT timings or process RAM.

        A dot product of length n is charged 2*n; each scalar nonlinearity,
        addition, multiplication, division or square root is one unit. Counts
        deliberately retain per-node feature projection even if a later batched
        implementation could share it. Payload words count float64 scalars.
        """
        ds, df, dx, p = self.cfg.state_dim, self.cfg.feature_dim, self.cfg.input_dim, self.cfg.p
        result = {"unit_definition": "dot_length_n=2n; scalar_operation=1; float64_word=8_bytes",
                "state_update_units": 2 * ds * ds + 2 * ds * df + 11 * ds,
                "readout_units": 2 * ds + 2 * df + 9 + int(self.cfg.readout_gain_mode == "directional"),
                "encoder_units": 2 * df * dx + 2 * df,
                "base_units": 2 * p * (dx + 1) + 3 * p + 3,
                "haar_transform_units_upper": 12 * p,
                "resident_words": ds + 4,
                "readout_normalization_units": 7 * ds * (self.tree.N if self.cfg.readout_mode == "directional" else 1),
                "readout_parameter_bytes": sum(self.weights[name].nbytes for name in ("v", "a_f", "a_xi", "beta_h"))
                                           + (self.readout_gain.nbytes if self.cfg.readout_gain_mode == "directional" else 0),
                "shared_weight_bytes": sum(a.nbytes for a in self.weights.values()),
                "tree_metadata_bytes": self.tree.metadata_nbytes}
        if self.cfg.readout_gain_mode == "directional":
            # Copy/finite checks are charged by the generic weight-size term.
            # This adds interval checks, bound scaling, broadcast/copy and max.
            result["gain_initialization_units"] = 12 * self.tree.N + 4
        return result

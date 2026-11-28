"""Actual resident/delete/zero-anchor replay protocol (manual chapter 4).

Time t starts at 1 and must increase by one. Only selected nodes are evaluated.
Shared features are appended exactly once, including when every node is off.
The latest feature is included in replay and is NEVER processed a second time.
Arrays retained here are real runtime payloads, not hidden all-node states.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np

from .model import FrozenModel
from .tree import replay_lengths


Config = Mapping[int, tuple[str, int]]


@dataclass
class ResidentState:
    value: np.ndarray
    timestamp: int
    age: int
    exact: bool


@dataclass
class StepResult:
    repair: np.ndarray
    coefficients: dict[int, float]
    node_stats: dict[int, dict[str, int | float | bool | str]]
    totals: dict[str, int | float]

    @property
    def correction(self) -> np.ndarray:
        return self.repair


class FrozenExecutor:
    def __init__(self, model: FrozenModel, W: int, budget: int | None = None,
                 *, enforce_grid: bool = True):
        if isinstance(W, bool) or not isinstance(W, (int, np.integer)) or W < 1:
            raise ValueError("W must be a positive integer")
        self.model = model
        self.tree = model.tree
        self.W = int(W)
        if budget is not None and (isinstance(budget, bool) or not isinstance(budget, (int, np.integer))):
            raise ValueError("Budget must be an integer")
        self.budget = self.tree.N if budget is None else int(budget)
        if not 0 <= self.budget <= self.tree.N:
            raise ValueError("Budget must be between zero and the node count")
        self.enforce_grid = enforce_grid
        self.allowed_widths = replay_lengths(self.W)
        self.buffer = np.zeros((self.W, model.cfg.feature_dim), dtype=np.float64)
        self.buffer_times = np.zeros(self.W, dtype=np.int64)
        self.states: dict[int, ResidentState] = {}
        self.config: dict[int, tuple[str, int]] = {}
        self.last_t = 0
        self._prepared_t = None
        self._pending_deletes: list[int] = []
        self.total_update_calls = self.total_readout_calls = self.total_rebuilds = 0
        self.total_carries = self.total_deletes = 0

    def prepare_block(self, config: Config, t: int) -> list[int]:
        """Validate and evict before the block's first node update.

        P nodes are never allowed to borrow a resident state. In particular,
        R->P deletes the old payload immediately even if node ID stays active.
        This method changes no feature or node state by computation.
        """
        if isinstance(t, bool) or not isinstance(t, (int, np.integer)) or t != self.last_t + 1:
            raise ValueError("Block preparation must precede the next unprocessed origin")
        self.tree.validate_config(config, self.budget, self.W)
        config = {int(node): (str(mode), int(width)) for node, (mode, width) in config.items()}
        if self.enforce_grid and any(width not in self.allowed_widths for _, width in config.values()):
            raise ValueError(f"Length must be in specification grid {self.allowed_widths}")
        deleted = []
        for node in list(self.states):
            if node not in config or config[node][0] != "R":
                del self.states[node]
                deleted.append(node)
        self._pending_deletes.extend(deleted)
        self.total_deletes += len(deleted)
        self.config = dict(sorted(config.items()))
        self._prepared_t = t
        return deleted

    def _append_feature(self, t: int, feature: np.ndarray) -> None:
        index = (t - 1) % self.W
        self.buffer[index] = feature
        self.buffer_times[index] = t

    def _replay(self, node: int, t: int, width: int) -> tuple[np.ndarray, int, bool]:
        start = max(1, t - width + 1)
        value = np.zeros((1, self.model.cfg.state_dim), dtype=np.float64)
        ids = [node]
        for history_t in range(start, t + 1):
            index = (history_t - 1) % self.W
            if self.buffer_times[index] != history_t:
                raise RuntimeError("Requested replay suffix is absent or non-contiguous")
            value = self.model.update(value, self.buffer[index], ids)
        return value[0], t - start + 1, start == 1

    def step(self, t: int, feature: np.ndarray, config: Config | None = None) -> StepResult:
        """Append one feature; return actual sparse correction and cost counts.

        ``resident_words`` includes the manual's four metadata words. Physical
        Python overhead is not represented by that theoretical payload model;
        measure RSS separately when reporting actual runtime memory. One shared
        temporary state workspace is charged even for per-origin replay.
        """
        if isinstance(t, bool) or not isinstance(t, (int, np.integer)) or t != self.last_t + 1:
            raise ValueError("Deployment time must begin at 1 and be consecutive")
        feature = np.asarray(feature, dtype=np.float64)
        if feature.shape != (self.model.cfg.feature_dim,) or not np.isfinite(feature).all():
            raise ValueError("Feature must be one finite vector of feature_dim values")
        if config is not None:
            candidate = dict(config)
            if candidate != self.config or self._prepared_t != t:
                self.prepare_block(candidate, t)
        self._append_feature(t, feature)
        coefficients: dict[int, float] = {}
        node_stats: dict[int, dict[str, int | float | bool | str]] = {}
        updates = carries = rebuilds = 0
        ds = self.model.cfg.state_dim
        for node, (mode, width) in self.config.items():
            old = self.states.get(node)
            can_carry = (mode == "R" and old is not None and old.timestamp == t - 1
                         and (old.exact or old.age + 1 >= width))
            if can_carry:
                value = self.model.update(old.value[None, :], feature, [node])[0]
                age, exact, calls = old.age + 1, old.exact, 1
                carries += 1
            else:
                # Release stale/insufficient R payload before allocating a new one.
                # This replacement is a rebuild, not a structural off/delete event.
                if node in self.states:
                    del self.states[node]
                value, age, exact = self._replay(node, t, width)
                calls = age
                rebuilds += 1
            coefficient = float(self.model.readout(value[None, :], feature, [node])[0])
            if not np.isfinite(value).all() or not np.isfinite(coefficient):
                raise FloatingPointError("Nonfinite memory state or coefficient")
            if np.max(np.abs(value), initial=0) > 1 + 1e-12:
                raise AssertionError("State escaped invariant cube")
            # Explicit amplitude clipping protects bounded-output accounting from
            # tiny floating-point overshoots, without a coupled global projection.
            coefficient = float(np.clip(coefficient, -self.model.amplitude, self.model.amplitude))
            coefficients[node] = coefficient
            if mode == "R":
                self.states[node] = ResidentState(value, t, age, exact)
            error_bound = 0.0 if exact else self.model.state_radius * float(self.model.rho[node] ** age)
            node_stats[node] = {
                "mode": mode, "w": width, "update_calls": calls, "readout_calls": 1,
                "carry": bool(can_carry), "rebuild": not bool(can_carry),
                "resident_words": ds + 4 if mode == "R" else 0,
                "state_payload_bytes": ds * 8 if mode == "R" else 0,
                "age": age, "exact_prefix": exact,
                "state_error_bound_real_arithmetic": error_bound,
                "coefficient_error_bound_real_arithmetic": self.model.readout_lipschitz * error_bound,
            }
            updates += calls
        self.last_t = t
        self.total_update_calls += updates
        self.total_readout_calls += len(coefficients)
        self.total_carries += carries
        self.total_rebuilds += rebuilds
        deletes = len(self._pending_deletes)
        self._pending_deletes.clear()
        repair = self.tree.reconstruct_sparse(coefficients)
        if np.linalg.norm(repair) > self.model.cfg.r_c + 1e-10:
            raise AssertionError("Sparse correction escaped amplitude budget")
        totals = {
            "update_calls": updates, "readout_calls": len(coefficients),
            "carry": carries, "rebuild": rebuilds, "deletes": deletes,
            "active_nodes": len(coefficients), "resident_nodes": len(self.states),
            "resident_words": len(self.states) * (ds + 4),
            "state_payload_bytes": len(self.states) * ds * 8,
            "shared_buffer_words": self.W * self.model.cfg.feature_dim,
            "shared_buffer_bytes": self.buffer.nbytes,
            "buffer_timestamp_words": self.W,
            "buffer_timestamp_bytes": self.buffer_times.nbytes,
            "workspace_words": ds + 4,
            "python_container_overhead_included": False,
        }
        return StepResult(repair, coefficients, node_stats, totals)

    def snapshot(self) -> dict[int, dict[str, object]]:
        """Explicit diagnostic copy; caller must account for retained snapshots."""
        return {node: {"state": state.value.copy(), "timestamp": state.timestamp,
                       "age": state.age, "exact": state.exact}
                for node, state in self.states.items()}

    @property
    def statesbytes(self) -> int:
        """Actual retained state-array payload, excluding Python object overhead."""
        return sum(state.value.nbytes for state in self.states.values())

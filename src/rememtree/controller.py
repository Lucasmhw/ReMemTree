"""Budgeted tree sampling and compact delayed Partition Tree Weighting.

This is the discrete controller in manual chapters 5--7, not a neural gate or
greedy top-k approximation.  Node ids, mode ids and global block ids are zero
based.  Arithmetic is float64; numerical tests do not constitute an interval
arithmetic certificate.  ``operation_count`` reports a declared scalar-work
proxy, not measured FLOPs, wall time, or the complete system cost.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Mapping, Sequence

import numpy as np


LOG2 = math.log(2.0)


def _logsumexp(x: np.ndarray) -> float:
    """Stable log(sum(exp(x))); -inf is allowed for impossible budgets."""
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return -math.inf
    largest = float(np.max(x))
    if largest == -math.inf:
        return largest
    return largest + math.log(float(np.exp(x - largest).sum()))


def _draw(log_weights: np.ndarray, rng: np.random.Generator) -> int:
    normalizer = _logsumexp(log_weights)
    if not math.isfinite(normalizer):
        raise FloatingPointError("Cannot sample an empty or nonfinite distribution")
    probabilities = np.exp(np.asarray(log_weights) - normalizer)
    # Correct only floating-point summation of a categorical distribution.
    probabilities /= probabilities.sum()
    return int(rng.choice(len(probabilities), p=probabilities))


def replay_lengths(W: int) -> tuple[int, ...]:
    """The specified powers-of-two grid, with W included exactly once."""
    if isinstance(W, bool) or not isinstance(W, (int, np.integer)) or W < 1:
        raise ValueError("W must be a positive integer")
    return tuple(sorted({1 << k for k in range(int(W).bit_length())} | {int(W)}))


def _topology(children: Sequence[Sequence[int | None]]):
    """Validate a connected rooted binary tree, independently of id order."""
    result = []
    N = len(children)
    if N < 1:
        raise ValueError("At least one contrast node is required")
    for row in children:
        if len(row) != 2:
            raise ValueError("Each node needs exactly two child slots")
        normalized = tuple(-1 if x is None else int(x) for x in row)
        if any(x < -1 or x >= N for x in normalized):
            raise ValueError("Child id is outside the candidate tree")
        result.append(normalized)
    parent = np.full(N, -1, dtype=np.int64)
    depth = np.zeros(N, dtype=np.int64)
    preorder: list[int] = []
    visiting: set[int] = set()
    visited: set[int] = set()

    def visit(node: int):
        if node in visiting or node in visited:
            raise ValueError("Tree has a cycle or a node with multiple parents")
        visiting.add(node)
        preorder.append(node)
        for child in result[node]:
            if child >= 0:
                if child == 0:
                    raise ValueError("Root cannot occur as a child")
                parent[child] = node
                depth[child] = depth[node] + 1
                visit(child)
        visiting.remove(node)
        visited.add(node)

    visit(0)
    if len(visited) != N:
        raise ValueError("All candidate nodes must descend from root 0")
    subtree_size = np.ones(N, dtype=np.int64)
    for node in reversed(preorder):
        subtree_size[node] += sum(
            int(subtree_size[c]) for c in result[node] if c >= 0
        )
    return tuple(result), parent, depth, tuple(preorder), subtree_size


@dataclass
class SpatialResult:
    """One reusable DP workspace; discard it before evaluating another interval."""

    log_partition: float
    marginals: np.ndarray | None
    tables: tuple[np.ndarray, ...]
    log_node_weights: np.ndarray
    log_weights: np.ndarray
    workspace_array_bytes: int


class SpatialTreeDP:
    """Exact finite-family recursion in log space (manual eqs. tree-dp etc.).

    A configuration is ancestor closed, has at most K active nodes, and uses
    exactly one of M modes for each active node. Empty configurations are legal.
    Evaluation does not enumerate configurations. The combination loop is
    O(N*K) on the manual's balanced tree and may be worse on arbitrary trees.
    """

    def __init__(self, children, K: int, M: int, debug: bool = True):
        self.children, self.parent, self.depth, self.preorder, self.subtree_size = _topology(children)
        self.N = len(self.children)
        self.K, self.M = int(K), int(M)
        if not 0 <= self.K <= self.N or self.M < 1:
            raise ValueError("Need 0 <= K <= N and M >= 1")
        self.debug = bool(debug)
        self.caps = np.minimum(self.subtree_size, self.K)
        # Per-node arrays of all valid (left budget, right budget, total budget).
        # Storage equals the tree convolution work. To retain the documented
        # O(N log K + NM) *workspace* bound, these pairs are generated on demand.
        self.operation_count = 0
        self.evaluation_count = 0
        self.sample_count = 0
        self.peak_workspace_array_bytes = 0

    @staticmethod
    def _child_table(tables, child):
        return tables[child] if child >= 0 else np.zeros(1, dtype=np.float64)

    def evaluate(self, log_weights, need_marginals: bool = True) -> SpatialResult:
        lw = np.asarray(log_weights, dtype=np.float64)
        if lw.shape != (self.N, self.M) or not np.isfinite(lw).all():
            raise ValueError(f"Finite log_weights shape {(self.N, self.M)} required")
        logP = np.array([_logsumexp(row) for row in lw], dtype=np.float64)
        self.operation_count += 5 * lw.size
        tables = [np.full(int(cap) + 1, -math.inf) for cap in self.caps]
        for node in reversed(self.preorder):
            tables[node][0] = 0.0
            left, right = self.children[node]
            dl = self._child_table(tables, left)
            dr = self._child_table(tables, right)
            for k in range(1, len(tables[node])):
                low = max(0, k - len(dr))
                high = min(len(dl) - 1, k - 1)
                if high >= low:
                    aa = np.arange(low, high + 1)
                    terms = dl[aa] + dr[k - 1 - aa]
                    tables[node][k] = logP[node] + _logsumexp(terms)
                    self.operation_count += 6 * len(terms) + 1
        logZ = _logsumexp(tables[0])
        self.operation_count += 5 * len(tables[0])
        marginals = None
        workspace = lw.nbytes + logP.nbytes + sum(a.nbytes for a in tables)
        if need_marginals:
            # logB = log(dZ / dD); the roots' dZ/dD[k] are all exactly one.
            logB = [np.full_like(tab, -math.inf) for tab in tables]
            logB[0].fill(0.0)
            logT = np.full(self.N, -math.inf)
            for node in self.preorder:
                left, right = self.children[node]
                dl = self._child_table(tables, left)
                dr = self._child_table(tables, right)
                for k in range(1, len(tables[node])):
                    low = max(0, k - len(dr))
                    high = min(len(dl) - 1, k - 1)
                    if high < low:
                        continue
                    aa = np.arange(low, high + 1)
                    bb = k - 1 - aa
                    partial = logB[node][k]
                    logT[node] = np.logaddexp(
                        logT[node], partial + _logsumexp(dl[aa] + dr[bb])
                    )
                    if left >= 0:
                        logB[left][aa] = np.logaddexp(
                            logB[left][aa], partial + logP[node] + dr[bb]
                        )
                    if right >= 0:
                        logB[right][bb] = np.logaddexp(
                            logB[right][bb], partial + logP[node] + dl[aa]
                        )
                    self.operation_count += 18 * len(aa) + 3
            marginals = np.exp(lw + logT[:, None] - logZ)
            workspace += sum(a.nbytes for a in logB) + logT.nbytes + marginals.nbytes
            self.operation_count += 3 * lw.size
            if self.debug:
                if not np.isfinite(marginals).all():
                    raise FloatingPointError("Nonfinite spatial marginals")
                if np.any(marginals < 0) or np.max(marginals.sum(axis=1)) > 1 + 1e-9:
                    raise AssertionError("Node marginal exceeds one")
                if marginals.sum() > self.K + 1e-8:
                    raise AssertionError("Expected active size exceeds the hard budget")
        # Small temporary vectors used in each convolution are no longer than K.
        workspace += 8 * (5 * (self.K + 1))
        self.peak_workspace_array_bytes = max(self.peak_workspace_array_bytes, workspace)
        self.evaluation_count += 1
        return SpatialResult(logZ, marginals, tuple(tables), logP, lw, workspace)

    def sample(self, result: SpatialResult, rng: np.random.Generator) -> dict[int, int]:
        """Ancestral sampling, with no independent-then-repair selection step."""
        total = _draw(result.tables[0], rng)
        chosen: dict[int, int] = {}
        pending = [(0, total)]
        self.operation_count += 6 * len(result.tables[0])
        while pending:
            node, k = pending.pop()
            if k == 0:
                continue
            mode = _draw(result.log_weights[node], rng)
            chosen[node] = mode
            left, right = self.children[node]
            dl = self._child_table(result.tables, left)
            dr = self._child_table(result.tables, right)
            low, high = max(0, k - len(dr)), min(len(dl) - 1, k - 1)
            aa = np.arange(low, high + 1)
            split = int(aa[_draw(dl[aa] + dr[k - 1 - aa], rng)])
            if right >= 0:
                pending.append((right, k - 1 - split))
            if left >= 0:
                pending.append((left, split))
            self.operation_count += 6 * (self.M + len(aa)) + 4
        if self.debug:
            self.validate(chosen)
        self.sample_count += 1
        return chosen

    def validate(self, config: Mapping[int, int]):
        if len(config) > self.K:
            raise AssertionError("Sampled configuration exceeds K")
        for node, mode in config.items():
            if not 0 <= node < self.N or not 0 <= mode < self.M:
                raise AssertionError("Invalid node or mode id")
            parent = int(self.parent[node])
            if parent >= 0 and parent not in config:
                raise AssertionError("Configuration is not ancestor closed")

    @property
    def metadata_array_bytes(self) -> int:
        return sum(a.nbytes for a in (self.parent, self.depth, self.subtree_size, self.caps))


@dataclass
class _Interval:
    start: int
    size: int
    cumulative: np.ndarray
    count: int = 0
    log_z: float = 0.0
    log_w: float = 0.0
    log_left_completed: float | None = None

    def contains(self, position: int) -> bool:
        return self.start <= position < self.start + self.size


class PTWLane:
    """One compact PTW lane; only its current root-to-leaf path owns arrays.

    observe() settles the current decision, then advances the local position.
    Completing an epoch first computes its final posterior weight, then resets
    statistics. No physical predictor state is stored or reset here.
    """

    def __init__(self, spatial: SpatialTreeDP, epoch_blocks: int, eta: float,
                 log_family_size: float | None = None):
        self.spatial = spatial
        self.epoch_blocks = int(epoch_blocks)
        if self.epoch_blocks < 1 or self.epoch_blocks & (self.epoch_blocks - 1):
            raise ValueError("epoch_blocks must be a positive power of two")
        self.eta = float(eta)
        if not math.isfinite(self.eta) or self.eta <= 0:
            raise ValueError("eta must be finite and positive")
        if log_family_size is None:
            zero = np.zeros((spatial.N, spatial.M))
            log_family_size = spatial.evaluate(zero, need_marginals=False).log_partition
        self.log_family_size = float(log_family_size)
        self.position = 0
        self.epoch = 0
        self.feedback_count = 0
        self.last_completed_log_weight: float | None = None
        self.stack: list[_Interval] = []
        self._descend_from_empty()

    def _new(self, start: int, size: int) -> _Interval:
        return _Interval(start, size, np.zeros((self.spatial.N, self.spatial.M)))

    def _descend_from_empty(self):
        if not self.stack:
            self.stack.append(self._new(0, self.epoch_blocks))
        while self.stack[-1].size > 1:
            parent = self.stack[-1]
            half = parent.size // 2
            start = parent.start + (half if self.position >= parent.start + half else 0)
            self.stack.append(self._new(start, half))

    def _child_log_product(self, level: int) -> float:
        interval = self.stack[level]
        child = self.stack[level + 1]
        if child.start == interval.start:
            return child.log_w  # Unobserved right child has W=1, log W=0.
        if interval.log_left_completed is None:
            raise AssertionError("Right half reached before saving its left weight")
        return interval.log_left_completed + child.log_w

    def temporal_weights(self) -> np.ndarray:
        beta = np.zeros(len(self.stack))
        reach = 1.0
        for level, interval in enumerate(self.stack):
            if interval.size == 1:
                beta[level] = reach
                break
            split = self._child_log_product(level)
            log_tau = interval.log_z - float(np.logaddexp(interval.log_z, split))
            tau = math.exp(log_tau)
            beta[level] = reach * tau
            # expm1 retains the very small split probability when tau ~ 1.
            reach *= -math.expm1(log_tau)
        beta /= beta.sum()
        return beta

    def policy(self) -> tuple[np.ndarray, np.ndarray]:
        """First pass: all unconditional exploitation mode marginals."""
        beta = self.temporal_weights()
        mixture = np.zeros((self.spatial.N, self.spatial.M))
        for weight, interval in zip(beta, self.stack):
            lw = -self.eta * (interval.cumulative - interval.count / 2.0)
            result = self.spatial.evaluate(lw, need_marginals=True)
            mixture += weight * result.marginals
            # No interval retains result.tables or result.marginals.
            del result
        self.spatial.operation_count += 2 * mixture.size * len(self.stack)
        return mixture, beta

    def sample_component(self, level: int, rng: np.random.Generator) -> dict[int, int]:
        """Second pass: recompute only the chosen interval's sampling table."""
        interval = self.stack[int(level)]
        lw = -self.eta * (interval.cumulative - interval.count / 2.0)
        result = self.spatial.evaluate(lw, need_marginals=False)
        return self.spatial.sample(result, rng)

    def observe(self, estimated_losses: np.ndarray):
        estimate = np.asarray(estimated_losses, dtype=np.float64)
        expected_shape = (self.spatial.N, self.spatial.M)
        if estimate.shape != expected_shape or not np.isfinite(estimate).all() or np.any(estimate < 0):
            raise ValueError(f"Nonnegative finite estimates of shape {expected_shape} required")
        for interval in self.stack:
            interval.cumulative += estimate
            interval.count += 1
            lw = -self.eta * (interval.cumulative - interval.count / 2.0)
            logZ = self.spatial.evaluate(lw, need_marginals=False).log_partition
            interval.log_z = (
                logZ - self.log_family_size
                - self.eta * interval.count * self.spatial.K / 2.0
            )
        self.spatial.operation_count += 3 * estimate.size * len(self.stack)
        for level in range(len(self.stack) - 1, -1, -1):
            interval = self.stack[level]
            interval.log_w = interval.log_z if interval.size == 1 else (
                float(np.logaddexp(interval.log_z, self._child_log_product(level))) - LOG2
            )
        self.feedback_count += 1
        self.position += 1
        if self.position == self.epoch_blocks:
            self.last_completed_log_weight = self.stack[0].log_w
            self.epoch += 1
            self.position = 0
            self.stack.clear()
            self._descend_from_empty()
            return
        while not self.stack[-1].contains(self.position):
            completed = self.stack.pop()
            parent = self.stack[-1]
            if completed.start == parent.start:
                parent.log_left_completed = completed.log_w
        self._descend_from_empty()
        if self.spatial.debug:
            assert len(self.stack) == self.epoch_blocks.bit_length()
            assert all(interval.contains(self.position) for interval in self.stack)

    @property
    def array_bytes(self) -> int:
        return sum(interval.cumulative.nbytes for interval in self.stack)


@dataclass
class _PendingDecision:
    block_id: int
    lane: int
    epoch: int
    position: int
    nodes: np.ndarray
    modes: np.ndarray
    probabilities: np.ndarray

    @property
    def array_bytes(self):
        return self.nodes.nbytes + self.modes.nbytes + self.probabilities.nbytes


class TreeController:
    """Delayed, exploratory PTW mixture over budgeted spatial trees.

    ``feedback(block, losses)`` accepts normalized single-audit h in [0,1],
    including the *complete block* resource bill divided by H. It performs
    inverse-probability weighting itself using issuance-time unconditional pi.
    The caller must ensure both label and block resource bill are mature.
    No future observations, neural outputs, or prediction states enter here.
    """

    def __init__(self, children, K: int, W: int, H: int, D: int,
                 epoch_blocks: int = 32, eta: float = 0.1,
                 epsilon: float = 0.1, seed: int = 20261127,
                 debug: bool = True):
        started = time.perf_counter()
        self.windows = replay_lengths(W)
        self.modes = tuple((kind, w) for kind in ("R", "P") for w in self.windows)
        self.mode_to_index = {mode: index for index, mode in enumerate(self.modes)}
        self.K, self.W, self.H, self.D = int(K), int(W), int(H), int(D)
        if self.D < 1 or self.H < self.D:
            raise ValueError("This version requires H >= D >= 1")
        self.epsilon = float(epsilon)
        if not 0 < self.epsilon < 1:
            raise ValueError("Need 0 < epsilon < 1 for exploration coverage")
        self.spatial = SpatialTreeDP(children, self.K, len(self.modes), debug=debug)
        self.N, self.M = self.spatial.N, self.spatial.M
        self.d = self.N * self.M
        if self.K < int(self.spatial.depth.max()) + 1:
            raise ValueError("K must fit every ancestor chain; prune unreachable nodes explicitly first")
        zero_result = self.spatial.evaluate(np.zeros((self.N, self.M)), need_marginals=False)
        self.log_family_size = zero_result.log_partition
        self.q = 1 + math.ceil(self.D / self.H)
        self.lanes = [PTWLane(self.spatial, epoch_blocks, eta, self.log_family_size) for _ in range(self.q)]
        default = self.mode_to_index[("P", 1)]
        self.exploration_marginals = np.full((self.N, self.M), 1.0 / self.d)
        self.exploration_marginals[:, default] = (
            1 + self.M * (self.spatial.subtree_size - 1)
        ) / self.d
        self.default_mode = default
        seed_sequences = np.random.SeedSequence(seed).spawn(3)
        self.exploration_rng, self.temporal_rng, self.spatial_rng = (
            np.random.default_rng(s) for s in seed_sequences
        )
        self.pending: dict[int, _PendingDecision] = {}
        self.next_block_id = 0
        self.debug = bool(debug)
        self.elapsed_seconds = 0.0
        self.peak_live_array_bytes = self.controller_array_bytes
        self.initialization_seconds = time.perf_counter() - started
        self.initialization_operation_count = self.spatial.operation_count

    @property
    def controller_array_bytes(self) -> int:
        """Persistent numeric arrays; Python object and allocator overhead excluded."""
        return (sum(lane.array_bytes for lane in self.lanes)
                + self.exploration_marginals.nbytes + self.spatial.metadata_array_bytes)

    @property
    def archive_array_bytes(self) -> int:
        """Issuance probabilities/identifiers only; runner's audit payload is extra."""
        return sum(record.array_bytes for record in self.pending.values())

    def _stats(self, started: float, before_ops: int, transient_bytes: int = 0):
        elapsed = time.perf_counter() - started
        self.elapsed_seconds += elapsed
        resident = self.controller_array_bytes
        archive = self.archive_array_bytes
        live = resident + archive + transient_bytes + self.spatial.peak_workspace_array_bytes
        self.peak_live_array_bytes = max(self.peak_live_array_bytes, live)
        return {
            "elapsed_seconds": elapsed,
            "operation_count": int(self.spatial.operation_count - before_ops),
            "operation_unit": "declared_scalar_work_proxy",
            "controller_array_bytes": resident,
            "archive_array_bytes": archive,
            "workspace_array_bytes_upper": self.spatial.peak_workspace_array_bytes,
            "peak_live_array_bytes_upper": self.peak_live_array_bytes,
        }

    def choose(self, block_id: int) -> tuple[dict[int, tuple[str, int]], dict]:
        if block_id != self.next_block_id:
            raise ValueError(f"Expected block {self.next_block_id}, got {block_id}")
        lane_index = int(block_id) % self.q
        if any(record.lane == lane_index for record in self.pending.values()):
            raise RuntimeError("Settle the previous feedback in this lane before choosing again")
        started = time.perf_counter()
        before_ops = self.spatial.operation_count
        lane = self.lanes[lane_index]
        exploit, beta = lane.policy()
        marginal = (1 - self.epsilon) * exploit + self.epsilon * self.exploration_marginals
        self.spatial.operation_count += 3 * self.d
        if self.debug:
            assert np.isfinite(marginal).all()
            assert marginal.min() >= self.epsilon / self.d - 1e-14
            assert marginal.sum() <= self.K + 1e-8
        exploring = self.exploration_rng.random() < self.epsilon
        component: int | None = None
        if exploring:
            flat = int(self.exploration_rng.integers(self.d))
            node, mode = divmod(flat, self.M)
            selected = {node: mode}
            while self.spatial.parent[node] >= 0:
                node = int(self.spatial.parent[node])
                selected[node] = self.default_mode
            self.spatial.operation_count += 3 * len(selected)
        else:
            component = int(self.temporal_rng.choice(len(beta), p=beta))
            selected = lane.sample_component(component, self.spatial_rng)
        self.spatial.validate(selected)
        nodes = np.array(sorted(selected), dtype=np.int64)
        modes = np.array([selected[int(n)] for n in nodes], dtype=np.int64)
        probabilities = marginal[nodes, modes].copy()
        self.pending[int(block_id)] = _PendingDecision(
            int(block_id), lane_index, lane.epoch, lane.position,
            nodes, modes, probabilities,
        )
        self.next_block_id += 1
        config = {int(n): self.modes[int(m)] for n, m in zip(nodes, modes)}
        metadata = {
            "block_id": int(block_id), "lane": lane_index,
            "epoch": lane.epoch, "local_position": lane.position,
            "exploring": bool(exploring), "temporal_component": component,
            "temporal_weights": beta.tolist(),
            "temporal_intervals": [(v.start, v.size) for v in lane.stack],
            "selected_probabilities": {int(n): float(p) for n, p in zip(nodes, probabilities)},
            "selected_mode_indices": {int(n): int(m) for n, m in zip(nodes, modes)},
            "marginals": marginal,
        }
        metadata.update(self._stats(started, before_ops, 2 * marginal.nbytes + beta.nbytes))
        return config, metadata

    def feedback(self, block_id: int, normalized_selected_losses) -> dict:
        if block_id not in self.pending:
            raise ValueError("Unknown or already settled block")
        started = time.perf_counter()
        before_ops = self.spatial.operation_count
        record = self.pending[block_id]
        lane = self.lanes[record.lane]
        if lane.epoch != record.epoch or lane.position != record.position:
            raise AssertionError("Feedback would enter the wrong lane epoch or position")
        loss = normalized_selected_losses
        if isinstance(loss, Mapping):
            if set(loss) != set(map(int, record.nodes)):
                raise ValueError("Feedback must contain exactly the selected node ids")
            values = np.array([loss[int(n)] for n in record.nodes], dtype=np.float64)
        else:
            values = np.asarray(loss, dtype=np.float64)
            if values.shape == (self.N, self.M):
                values = values[record.nodes, record.modes]
            if values.shape != (len(record.nodes),):
                raise ValueError("Feedback values must follow sorted selected node order")
        if not np.isfinite(values).all() or np.any(values < 0) or np.any(values > 1):
            raise ValueError("Normalized audit values must lie in [0,1]; do not silently clip")
        estimate = np.zeros((self.N, self.M))
        estimate[record.nodes, record.modes] = values / record.probabilities
        self.spatial.operation_count += 2 * len(values)
        # Estimates can exceed 1. Clipping here would break unbiasedness.
        lane.observe(estimate)
        del self.pending[block_id]
        stats = self._stats(started, before_ops, estimate.nbytes + values.nbytes)
        stats.update({
            "block_id": int(block_id), "lane": record.lane,
            "epoch_before": record.epoch, "epoch_after": lane.epoch,
            "max_importance_estimate": float(estimate.max()),
            "settled_selected_count": len(record.nodes),
        })
        return stats

    def diagnostic_state(self) -> dict:
        """Small summary; no per-block history is retained by this controller."""
        return {
            "next_block_id": self.next_block_id,
            "pending_blocks": sorted(self.pending),
            "lane_positions": [lane.position for lane in self.lanes],
            "lane_epochs": [lane.epoch for lane in self.lanes],
            "active_interval_counts": [len(lane.stack) for lane in self.lanes],
            "array_bytes": self.controller_array_bytes,
            "archive_array_bytes": self.archive_array_bytes,
            "peak_live_array_bytes_upper": self.peak_live_array_bytes,
            "operation_count_total": self.spatial.operation_count,
            "elapsed_seconds_total": self.elapsed_seconds,
            "initialization_seconds": self.initialization_seconds,
            "initialization_operation_count": self.initialization_operation_count,
            "dp_evaluations": self.spatial.evaluation_count,
        }


# Descriptive alias for callers that used the shorter name in design notes.
Controller = TreeController

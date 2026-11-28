"""Balanced output-contrast tree, not an input signal decomposition.

Specification: model manual chapter 2, equations ``haar``, ``orthogonal`` and
``nodecode``. Node IDs are ZERO BASED in breadth-first order. Original manual
IDs for a power-of-two dimension equal these IDs plus one. A coordinate leaf
is not a predictive node; a p-dimensional target has p-1 predictive nodes.
Production transforms use prefix/range sums and O(p) metadata, never a stored
dense p by (p-1) matrix. ``directions`` is an explicit diagnostic convenience.
"""
from __future__ import annotations

from collections import deque
from typing import Mapping

import numpy as np


class HaarTree:
    basis = "contrast"
    has_mean_direction = False
    mean_node = None

    def __init__(self, p: int):
        if isinstance(p, bool) or int(p) != p or p < 2:
            raise ValueError("The strict contrast model requires integer p >= 2")
        self.p = int(p)
        ranges: list[tuple[int, int, int]] = [(0, self.p, 0)]
        children: list[tuple[int | None, int | None]] = []
        parents = [-1]
        queue = deque([0])
        while queue:
            node = queue.popleft()
            start, stop, depth = ranges[node]
            mid = start + (stop - start) // 2
            child_ids = []
            for left, right in ((start, mid), (mid, stop)):
                if right - left >= 2:
                    child = len(ranges)
                    ranges.append((left, right, depth + 1))
                    parents.append(node)
                    queue.append(child)
                    child_ids.append(child)
                else:
                    child_ids.append(None)
            children.append(tuple(child_ids))
        self.children = tuple(children)
        self.n_nodes = self.N = len(ranges)
        self.parent = np.asarray(parents, dtype=np.int64)
        self.start = np.asarray([a for a, _, _ in ranges], dtype=np.int64)
        self.stop = np.asarray([b for _, b, _ in ranges], dtype=np.int64)
        self.mid = self.start + (self.stop - self.start) // 2
        self.depths = self.depth = np.asarray([d for _, _, d in ranges], dtype=np.int64)
        self.max_depth = int(self.depth.max())
        n_left, n_right = self.mid - self.start, self.stop - self.mid
        n = n_left + n_right
        self.left_weight = np.sqrt(n_right / (n_left * n))
        self.right_weight = -np.sqrt(n_left / (n_right * n))
        self.position_codes = self.node_codes = np.column_stack((
            self.depth / max(1, self.max_depth),
            (self.start + self.stop) / (2 * self.p),
        ))
        self.subtree_sizes = np.ones(self.N, dtype=np.int64)
        for node in range(self.N - 1, 0, -1):
            self.subtree_sizes[self.parent[node]] += self.subtree_sizes[node]
        assert self.N == self.p - 1
        for value in vars(self).values():
            if isinstance(value, np.ndarray):
                value.setflags(write=False)

    @property
    def directions(self) -> np.ndarray:
        """Diagnostic matrix [N,p]; allocated on request, NOT retained."""
        return self.reconstruct(np.eye(self.N, dtype=np.float64))

    def project(self, values: np.ndarray) -> np.ndarray:
        """Apply all contrast inner products: [...,p] -> [...,N], O(p)."""
        values = np.asarray(values)
        if values.ndim == 0 or values.shape[-1] != self.p:
            raise ValueError(f"Expected final target dimension {self.p}")
        prefix = np.concatenate((np.zeros_like(values[..., :1]),
                                 np.cumsum(values, axis=-1)), axis=-1)
        return ((prefix[..., self.mid] - prefix[..., self.start]) * self.left_weight
                + (prefix[..., self.stop] - prefix[..., self.mid]) * self.right_weight)

    def reconstruct(self, coefficients: np.ndarray) -> np.ndarray:
        """Contrast synthesis [...,N] -> [...,p], via O(p) range additions."""
        coefficients = np.asarray(coefficients)
        if coefficients.ndim == 0 or coefficients.shape[-1] != self.N:
            raise ValueError(f"Expected final coefficient dimension {self.N}")
        diff = np.zeros(coefficients.shape[:-1] + (self.p + 1,),
                        dtype=np.result_type(coefficients.dtype, np.float64))
        for node in range(self.N):
            value = coefficients[..., node]
            diff[..., self.start[node]] += value * self.left_weight[node]
            diff[..., self.mid[node]] += value * (self.right_weight[node] - self.left_weight[node])
            diff[..., self.stop[node]] -= value * self.right_weight[node]
        return np.cumsum(diff, axis=-1)[..., :-1]

    def reconstruct_sparse(self, coefficients: Mapping[int, float]) -> np.ndarray:
        """One sparse correction, O(p + selected nodes), without dense basis."""
        diff = np.zeros(self.p + 1, dtype=np.float64)
        for node, value in coefficients.items():
            self.validate_node(node)
            diff[self.start[node]] += value * self.left_weight[node]
            diff[self.mid[node]] += value * (self.right_weight[node] - self.left_weight[node])
            diff[self.stop[node]] -= value * self.right_weight[node]
        return np.cumsum(diff)[:-1]

    def validate_node(self, node: int) -> None:
        if isinstance(node, bool) or not isinstance(node, (int, np.integer)) or not 0 <= node < self.N:
            raise ValueError(f"Invalid zero-based node ID: {node}")

    def validate_config(self, config: Mapping[int, tuple[str, int]],
                        budget: int | None = None, max_window: int | None = None) -> None:
        if budget is not None and len(config) > budget:
            raise ValueError("Configuration exceeds activation budget")
        for node, (mode, width) in config.items():
            self.validate_node(node)
            if mode not in {"R", "P"}:
                raise ValueError("Modes are 'R' (resident) and 'P' (per-origin replay)")
            if isinstance(width, bool) or not isinstance(width, (int, np.integer)) or width < 1:
                raise ValueError("Replay length must be a positive integer")
            if max_window is not None and width > max_window:
                raise ValueError("Replay request exceeds the actual shared buffer")
            parent = self.parent[node]
            if parent >= 0 and parent not in config:
                raise ValueError("Configuration must be ancestor-closed")

    @property
    def metadata_nbytes(self) -> int:
        """NumPy metadata payload bytes; Python containers are not included."""
        arrays = {id(v): v for v in vars(self).values() if isinstance(v, np.ndarray)}
        return sum(v.nbytes for v in arrays.values())


class CompleteHaarTree(HaarTree):
    """Complete p-direction basis with a constant root above the old tree.

    Node0 is c_mean = ones(p)/sqrt(p). Every old contrast node is shifted by
    one, with the old root as the mean root's sole child. Its range-addition
    representation uses [start,mid,stop]=[0,p,p] and weights [1/sqrt(p),0],
    so the existing O(p) projection/synthesis kernels need no dense basis.
    The original HaarTree constructor and arithmetic remain unchanged.
    """
    basis = "complete"
    has_mean_direction = True
    mean_node = 0

    def __init__(self, p: int):
        super().__init__(p)
        self.children = ((1, None),) + tuple(
            tuple(None if child is None else child + 1 for child in pair)
            for pair in self.children)
        self.parent = np.concatenate((np.array([-1], dtype=np.int64), self.parent + 1))
        self.start = np.concatenate((np.array([0], dtype=np.int64), self.start))
        self.mid = np.concatenate((np.array([self.p], dtype=np.int64), self.mid))
        self.stop = np.concatenate((np.array([self.p], dtype=np.int64), self.stop))
        self.depths = self.depth = np.concatenate((np.array([0], dtype=np.int64), self.depth + 1))
        self.max_depth = int(self.depth.max())
        self.left_weight = np.concatenate((np.array([1 / np.sqrt(self.p)]), self.left_weight))
        self.right_weight = np.concatenate((np.array([0.0]), self.right_weight))
        self.n_nodes = self.N = self.p
        self.position_codes = self.node_codes = np.column_stack((
            self.depth / max(1, self.max_depth),
            (self.start + self.stop) / (2 * self.p),
        ))
        self.subtree_sizes = np.concatenate((np.array([self.N], dtype=np.int64), self.subtree_sizes))
        for value in vars(self).values():
            if isinstance(value, np.ndarray):
                value.setflags(write=False)


def make_tree(p: int, basis: str = "contrast") -> HaarTree:
    """Explicit basis choice; legacy checkpoints omit it and stay contrast."""
    if basis == "contrast":
        return HaarTree(p)
    if basis == "complete":
        return CompleteHaarTree(p)
    raise ValueError("basis must be 'contrast' or 'complete'")


def replay_lengths(max_window: int) -> tuple[int, ...]:
    """Specification grid {1,2,4,...} union {W}, with duplicates removed."""
    if isinstance(max_window, bool) or not isinstance(max_window, (int, np.integer)) or max_window < 1:
        raise ValueError("max_window must be a positive integer")
    widths = []
    value = 1
    while value <= max_window:
        widths.append(value)
        value *= 2
    return tuple(sorted(set(widths + [int(max_window)])))

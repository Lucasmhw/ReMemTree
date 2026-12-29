"""A separately identified full-retention, fixed-timescale forecasting extension.

Memory stores causal exponential averages of bounded local observations. Because
its update has no learned weights, complete chronological states can be cached
exactly before randomly sampling supervised origins. This is not the historical
nonlinear-state model and does not inherit its sparse-controller theorem.
"""
from dataclasses import asdict, dataclass
import math
import numpy as np
import torch
from torch import nn
from .tree import make_tree


def direction_l1(tree):
    return ((tree.mid-tree.start)*np.abs(tree.left_weight)
            + (tree.stop-tree.mid)*np.abs(tree.right_weight))


@dataclass(frozen=True)
class SpectrumConfig:
    p: int
    lookback: int
    width: int = 64
    half_lives: tuple = (1., 4., 16., 64.)
    view: str = 'channel'
    dropout: float = .1
    correction_radius: float = 2.
    base_radius: float = 6.

    def __post_init__(self):
        for name in ('p', 'lookback', 'width'):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, int) or v < 1:
                raise ValueError('Positive integer dimensions required')
        if self.p < 2 or self.view not in ('channel', 'tree'):
            raise ValueError('Invalid channel count or feature view')
        if not self.half_lives or any(not math.isfinite(v) or v <= 0 for v in self.half_lives):
            raise ValueError('Positive finite half lives required')
        if not 0 <= self.dropout < 1 or not all(math.isfinite(v) and v > 0 for v in (self.correction_radius, self.base_radius)):
            raise ValueError('Invalid bounds')

    def to_dict(self):
        result = asdict(self)
        result['half_lives'] = list(self.half_lives)
        return result


def ema_states(drivers, half_lives):
    """drivers [T,p]; returns states [T,p,K], starting at zero at the split."""
    drivers = np.asarray(drivers, dtype=np.float64)
    halves = np.asarray(half_lives, dtype=np.float64)
    if drivers.ndim != 2 or not np.isfinite(drivers).all() or halves.ndim != 1 or not len(halves) or not np.isfinite(halves).all() or np.any(halves <= 0):
        raise ValueError('Invalid causal memory inputs')
    rho = np.exp2(-1. / halves)
    state = np.zeros((drivers.shape[1], len(halves)))
    result = np.empty((len(drivers), *state.shape))
    for t, driver in enumerate(drivers):
        state = rho * state + (1. - rho) * driver[:, None]
        result[t] = state
    return result


def prepare_features(frame, cfg, memory='full', dtype=np.float32):
    if memory not in ('full', 'instant', 'zero'):
        raise ValueError('Unknown memory ablation')
    if frame.lookback != cfg.lookback or frame.truth.shape[1] != cfg.p:
        raise ValueError('Frame dimensions differ')
    window = frame.x.reshape(-1, cfg.lookback, cfg.p) * math.sqrt(cfg.lookback * cfg.p)
    current = window[:, 0]
    # Recover the causally available current sample from its clipped coordinates.
    # Averaging the local current directly would be identically zero in last mode.
    canonical = np.clip(frame.offset + frame.scale * current, -1000., 1000.)
    if memory == 'full':
        states = ema_states(canonical, cfg.half_lives)
        local_states = np.clip((states - frame.offset[:, :, None]) / frame.scale[:, :, None], -6., 6.)
    elif memory == 'instant':
        local_states = np.broadcast_to(current[:, :, None], (*current.shape, len(cfg.half_lives)))
    else:
        local_states = np.zeros((*current.shape, len(cfg.half_lives)))
    memory_features = local_states - current[:, :, None]
    tree = make_tree(cfg.p, 'complete')
    if cfg.view == 'tree':
        # Positive L1 normalization keeps every projected coordinate in [-6,6].
        norms = direction_l1(tree)
        window = tree.project(window) / norms
        memory_features = (tree.project(memory_features.transpose(0, 2, 1)) / norms).transpose(0, 2, 1)
    # Memory-minus-current features encode slow departures from the current level.
    features = np.concatenate([window.transpose(0, 2, 1), memory_features], axis=-1)
    return np.ascontiguousarray(features, dtype=dtype)


class SpectrumTree(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.tree = make_tree(cfg.p, 'complete')
        self.encoder = nn.Sequential(nn.Linear(cfg.lookback + len(cfg.half_lives), cfg.width),
                                     nn.GELU(), nn.Dropout(cfg.dropout),
                                     nn.Linear(cfg.width, cfg.width), nn.GELU())
        self.head = nn.Parameter(torch.zeros(cfg.p, cfg.width))
        self.bias = nn.Parameter(torch.zeros(cfg.p))
        self.register_buffer('base_weight', torch.zeros(cfg.p, cfg.p * cfg.lookback + 1))
        self.register_buffer('start', torch.tensor(self.tree.start.copy()))
        self.register_buffer('mid', torch.tensor(self.tree.mid.copy()))
        self.register_buffer('stop', torch.tensor(self.tree.stop.copy()))
        self.register_buffer('left', torch.tensor(self.tree.left_weight.copy(), dtype=torch.float32))
        self.register_buffer('right', torch.tensor(self.tree.right_weight.copy(), dtype=torch.float32))
        self.register_buffer('l1', torch.tensor(direction_l1(self.tree), dtype=torch.float32))

    def _apply(self, fn, recurse=True):
        result = super()._apply(fn, recurse=recurse)
        for name, arr in [('left', self.tree.left_weight), ('right', self.tree.right_weight),
                          ('l1', direction_l1(self.tree))]:
            setattr(self, name, torch.as_tensor(arr.copy(), dtype=self.base_weight.dtype, device=self.base_weight.device))
        return result

    def project(self, x):
        # x [B,p,width]; prefix sums, without retaining a dense p-by-p basis.
        prefix = torch.cat([torch.zeros_like(x[:, :1]), torch.cumsum(x, dim=1)], dim=1)
        return ((prefix[:, self.mid] - prefix[:, self.start]) * self.left[None, :, None]
                + (prefix[:, self.stop] - prefix[:, self.mid]) * self.right[None, :, None])

    def reconstruct(self, coefficients):
        # Deterministic interval synthesis; no CUDA atomic scatter operations.
        difference = coefficients.new_zeros((len(coefficients), self.cfg.p + 1))
        for i, (a, b, c) in enumerate(zip(self.tree.start, self.tree.mid, self.tree.stop)):
            v = coefficients[:, i]
            difference[:, a] = difference[:, a] + v * self.left[i]
            difference[:, b] = difference[:, b] + v * (self.right[i] - self.left[i])
            difference[:, c] = difference[:, c] - v * self.right[i]
        return torch.cumsum(difference, dim=1)[:, :-1]

    def base(self, x):
        v = x @ self.base_weight[:, :-1].T + self.base_weight[:, -1]
        return v / torch.clamp(torch.linalg.vector_norm(v, dim=-1, keepdim=True) / self.cfg.base_radius, min=1.)

    def forward(self, x, features):
        encoded = self.encoder(features)
        if self.cfg.view == 'channel':
            encoded = self.project(encoded) / self.l1[None, :, None]
        coefficients = (self.cfg.correction_radius / math.sqrt(self.cfg.p)) * torch.tanh((encoded * self.head).sum(-1) + self.bias)
        return self.base(x) + self.reconstruct(coefficients)


def predict_spectrum(model, frame, variant='full', batch_size=512):
    if variant not in ('full', 'reference', 'instant', 'zero'):
        raise ValueError('Unknown prediction variant')
    model.eval()
    features = None if variant == 'reference' else prepare_features(frame, model.cfg, 'full' if variant == 'full' else variant)
    device, dtype = model.base_weight.device, model.base_weight.dtype
    result = []
    with torch.no_grad():
        for a in range(0, len(frame.x), batch_size):
            x = torch.as_tensor(frame.x[a:a+batch_size], dtype=dtype, device=device)
            local = model.base(x) if features is None else model(x, torch.as_tensor(features[a:a+batch_size], dtype=dtype, device=device))
            result.append(local.cpu().numpy())
    return frame.restore(np.concatenate(result).astype(np.float64))

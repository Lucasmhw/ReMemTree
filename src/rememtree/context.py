"""Causal local coordinates for a separately identified forecasting extension.

The original ReMemTree model/checkpoint format is not changed. Context statistics
use observed history only; future labels are used solely to construct supervised
targets. A diagonal output rescaling changes the physical-space loss geometry:
the legacy controller's orthogonal-loss theorem is NOT inherited unchanged.
"""
from dataclasses import dataclass, asdict
import math
import numpy as np
from .train import fit_ridge


@dataclass(frozen=True)
class ContextConfig:
    mode: str = 'last'
    feature_clip: float = 6.0
    input_clip: float = 1000.0
    scale_floor: float = 0.1
    scale_ceiling: float = 10.0
    base_radius: float = 6.0

    def __post_init__(self):
        if self.mode not in {'identity','last','mean','revin'}:
            raise ValueError('Unknown context mode')
        values=(self.feature_clip,self.input_clip,self.scale_floor,self.scale_ceiling,self.base_radius)
        if any(not math.isfinite(v) or v<=0 for v in values) or self.scale_floor>self.scale_ceiling:
            raise ValueError('Context bounds must be finite, positive and ordered')

    def to_dict(self): return asdict(self)


@dataclass
class ContextFrame:
    x: np.ndarray
    offset: np.ndarray
    scale: np.ndarray
    target: np.ndarray
    truth: np.ndarray
    label_mask: np.ndarray
    lookback: int
    horizon: int

    def restore(self, prediction):
        if np.shape(prediction)!=self.truth.shape: raise ValueError('Prediction shape differs')
        return self.offset + self.scale * (prediction * math.sqrt(self.truth.shape[1]))


def context_inputs(z, lookback, cfg):
    """Current-to-oldest inputs; zero local padding, excluding padding from stats."""
    z=np.asarray(z,dtype=np.float64)
    if z.ndim!=2 or not len(z) or not np.isfinite(z).all(): raise ValueError('Finite [time,channel] input required')
    if isinstance(lookback,bool) or not isinstance(lookback,int) or lookback<1: raise ValueError('Positive integer lookback required')
    z=np.clip(z,-cfg.input_clip,cfg.input_clip)
    n,p=z.shape; count=np.minimum(np.arange(n)+1,lookback)
    cumulative=np.concatenate([np.zeros((1,p)),np.cumsum(z,axis=0)],axis=0)
    ends=np.arange(1,n+1); starts=np.maximum(0,ends-lookback)
    mean=(cumulative[ends]-cumulative[starts])/count[:,None]
    if cfg.mode=='identity': offset=np.zeros_like(z)
    elif cfg.mode=='last': offset=z.copy()
    else: offset=mean
    scale=np.ones_like(z)
    if cfg.mode=='revin':
        cumulative2=np.concatenate([np.zeros((1,p)),np.cumsum(z*z,axis=0)],axis=0)
        variance=(cumulative2[ends]-cumulative2[starts])/count[:,None]-mean*mean
        scale=np.clip(np.sqrt(np.maximum(variance,0.)),cfg.scale_floor,cfg.scale_ceiling)
    x=np.zeros((n,lookback,p),dtype=np.float64)
    for lag in range(min(lookback,n)):
        x[lag:,lag]=np.clip((z[:n-lag]-offset[lag:])/scale[lag:],-cfg.feature_clip,cfg.feature_clip)
    return x.reshape(n,-1)/math.sqrt(p*lookback),offset,scale


def make_context_frame(segment, scaler, cfg):
    z=(segment.raw-scaler.mean)/scaler.std
    x,offset,scale=context_inputs(z,segment.lookback,cfg)
    n=segment.n_origins; truth=z[segment.horizon:].copy()
    return ContextFrame(x[:n],offset[:n],scale[:n],
        (truth-offset[:n])/scale[:n]/math.sqrt(z.shape[1]),truth,
        segment.label_mask[segment.horizon:].copy(),segment.lookback,segment.horizon)


def fit_context_reference(frame, ridge, coupling='full', loss='mse', huber_delta=.5, irls_steps=12):
    """Persistence-centered ridge in local coordinates; finite IRLS for Huber.

    MSE fits sum(local-coordinate squared residual)+ridge*||deviation||^2.
    Huber weights are in per-channel normalized (pre-1/sqrt(p)) units. Its
    finite IRLS iterations are recorded, not claimed to be an exact optimum.
    Full coupling is MSE-only; robust channelwise fits avoid large per-output
    covariance matrices. Every missing target is excluded before arithmetic.
    """
    if coupling not in {'full','diagonal'} or loss not in {'mse','huber'}:
        raise ValueError('Unsupported reference specification')
    if loss=='huber' and coupling!='diagonal': raise ValueError('Huber is channelwise only')
    if not math.isfinite(ridge) or ridge<=0: raise ValueError('Positive ridge required')
    if not math.isfinite(huber_delta) or huber_delta<=0 or irls_steps<1: raise ValueError('Invalid IRLS settings')
    x,y,mask=frame.x,frame.target,frame.label_mask
    n,p=y.shape; L=frame.lookback
    if x.shape!=(n,L*p) or mask.shape!=y.shape or mask.dtype!=np.bool_: raise ValueError('Invalid reference arrays')
    current=x[:,:p]*math.sqrt(L)
    if coupling=='full':
        w=fit_ridge(x,y-current,ridge,mask)
        w[np.arange(p),np.arange(p)]+=math.sqrt(L)
        return w
    w=np.zeros((p,x.shape[1]+1),dtype=np.float64)
    for j in range(p):
        rows=mask[:,j]
        if not rows.any(): raise ValueError('No observed targets in a reference channel')
        columns=np.arange(j,L*p,p)
        design=np.concatenate([x[rows][:,columns],np.ones((rows.sum(),1))],axis=1)
        target=(y[rows,j]-current[rows,j])
        gram=design.T@design+ridge*np.eye(L+1)
        theta=np.linalg.solve(gram,design.T@target)
        if loss=='huber':
            for _ in range(irls_steps):
                residual=(design@theta-target)*math.sqrt(p)
                weights=np.minimum(1.,huber_delta/np.maximum(np.abs(residual),1e-12))
                gram=design.T@(weights[:,None]*design)+ridge*np.eye(L+1)
                theta=np.linalg.solve(gram,design.T@(weights*target))
        w[j,columns]=theta[:-1]; w[j,-1]=theta[-1]; w[j,j]+=math.sqrt(L)
    return w


def reference_predict(frame, weight, cfg):
    result=frame.x@weight[:,:-1].T+weight[:,-1]
    result=result/np.maximum(1.,np.linalg.norm(result,axis=-1,keepdims=True)/cfg.base_radius)
    return frame.restore(result)


def scores(prediction, truth, mask=None):
    error=np.asarray(prediction,dtype=np.float64)-np.asarray(truth,dtype=np.float64)
    if mask is not None: error=error[mask]
    if not error.size or not np.isfinite(error).all(): raise ValueError('Invalid scored residuals')
    return {'mse':float(np.mean(error*error)), 'mae':float(np.mean(np.abs(error)))}

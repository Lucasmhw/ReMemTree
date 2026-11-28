"""Pinned public downloads, train-only scaling and independent chronological segments.

No backfill/interpolation from the future. Missing values forward-fill causally; leading
incomplete rows are dropped. Hashes and column order are saved. Labels never cross splits.
"""
from __future__ import annotations
import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import io
import json
import numpy as np
import pandas as pd
import requests
from .utils import sha256, save_json

HF_REVISION = 'ffdb671c1a34bbed9fa689dbc4bcbf1ac7c5ba4a'
HF_BASE = f'https://huggingface.co/datasets/thuml/Time-Series-Library/resolve/{HF_REVISION}/'
REGISTRY = {
    'etth1': ('ETT-small/ETTh1.csv', 'industrial_transformer', 'hourly'),
    'etth2': ('ETT-small/ETTh2.csv', 'industrial_transformer', 'hourly'),
    'exchange_rate': ('exchange_rate/exchange_rate.csv', 'financial_fx', 'daily'),
    'illness': ('illness/national_illness.csv', 'public_health_surveillance', 'weekly'),
    'weather': ('weather/weather.csv', 'meteorology', '10 minutes'),
    'electricity': ('electricity/electricity.csv', 'electric_load', 'hourly'),
    'traffic': ('traffic/traffic.csv', 'road_occupancy', 'hourly'),
}
FRED_IDS = ['DEXUSEU','DEXJPUS','DEXUSUK','DEXCAUS','DEXSZUS','DEXCHUS','DEXUSAL','DEXKOUS']


def request_bytes(url):
    response = requests.get(url, timeout=(20, 150), headers={'User-Agent':'ReMemTree-research/0.1'})
    response.raise_for_status()
    if not response.content or response.content.lstrip().startswith(b'<!DOCTYPE'):
        raise ValueError(f'Expected CSV, not an HTML response: {url}')
    return response.content


def download(name, root='data', refresh=False, fred_end='2026-11-27'):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    path = root / f'{name}.csv'
    meta = path.with_suffix('.source.json')
    if path.exists() and meta.exists() and not refresh:
        info = json.loads(meta.read_text(encoding='utf-8'))
        if sha256(path) != info['sha256']: raise ValueError('Dataset hash changed; do not silently reuse it')
        return path
    sources = []
    if name == 'fred_fx8':
        frames = []
        for series in FRED_IDS:
            url = f'https://fred.stlouisfed.org/graph/graph.csv?id={series}&cosd=2000-01-01&coed={fred_end}'
            content = request_bytes(url)
            frame = pd.read_csv(io.BytesIO(content), na_values='.')
            frame = frame.rename(columns={frame.columns[0]:'date'}).set_index('date')
            frames.append(frame)
            sources.append({'url':url, 'series':series})
        frame = pd.concat(frames, axis=1).sort_index()
        frame = frame.loc[(frame.index >= '2000-01-01') & (frame.index <= fred_end)]
        frame = frame.dropna(how='all').ffill().dropna()
        frame.to_csv(path, index=True)
        domain, frequency = 'financial_fx_recent_snapshot', 'business_observation_days'
    else:
        rel, domain, frequency = REGISTRY[name]
        url = HF_BASE + rel + '?download=true'
        content = request_bytes(url)
        path.write_bytes(content)
        sources.append({'url':url, 'repository_revision':HF_REVISION})
    frame = pd.read_csv(path)
    info = {'dataset':name,'domain':domain,'frequency':frequency,'sources':sources,
            'retrieved_utc':datetime.now(timezone.utc).isoformat(), 'sha256':sha256(path),
            'rows':len(frame),'columns':list(frame.columns),'first_date':str(frame.iloc[0,0]),
            'last_date':str(frame.iloc[-1,0]), 'fred_cutoff':fred_end if name=='fred_fx8' else None,
            'license_note':'Retain source attribution; source dataset licensing applies. Raw data are not committed.'}
    save_json(meta, info)
    return path


@dataclass
class Scaler:
    mean: np.ndarray
    std: np.ndarray
    clip: float = 3.0
    def transform(self, values):
        return np.clip((values-self.mean)/self.std, -self.clip, self.clip)/np.sqrt(len(self.mean))
    def inverse(self, values):
        return values*np.sqrt(len(self.mean))*self.std+self.mean
    def to_dict(self): return {'mean':self.mean.tolist(),'std':self.std.tolist(),'clip':self.clip}
    @classmethod
    def from_dict(cls, x): return cls(np.asarray(x['mean']), np.asarray(x['std']), float(x['clip']))


@dataclass
class Segment:
    name: str
    y: np.ndarray
    raw: np.ndarray
    dates: np.ndarray
    global_start: int
    lookback: int
    horizon: int
    @property
    def n_origins(self): return len(self.y)-self.horizon
    def inputs(self):
        # Column groups are current, previous, ..., oldest, as in the specification.
        n,p = self.y.shape
        out = np.zeros((n,p*self.lookback), dtype=np.float64)
        for lag in range(self.lookback):
            if lag<n: out[lag:,lag*p:(lag+1)*p] = self.y[:n-lag]
        return out/np.sqrt(self.lookback)


def load_dataset(name, root, lookback, horizon, clip=3.0, max_channels=None, split='ratio', scaler=None):
    path = Path(root)/f'{name}.csv'
    raw_frame = pd.read_csv(path)
    date_col = raw_frame.columns[0]
    dates = raw_frame[date_col].astype(str)
    frame = raw_frame.drop(columns=[date_col]).apply(pd.to_numeric,errors='raise')
    frame = frame.replace([np.inf,-np.inf],np.nan).ffill()
    keep = frame.notna().all(axis=1)
    frame,dates = frame.loc[keep],dates.loc[keep]
    if max_channels is not None: frame=frame.iloc[:,:max_channels]
    values=frame.to_numpy(dtype=np.float64)
    n=len(values)
    if split=='ett_standard':
        if not name.startswith('etth') or n<20*30*24: raise ValueError('ETT standard split requires hourly ETT')
        cuts=[0,12*30*24,16*30*24,20*30*24]
    elif split=='ratio': cuts=[0,int(n*.7),int(n*.8),n]
    else: raise ValueError(f'Unknown split {split}')
    if scaler is None:
        training=values[:cuts[1]]
        scaler=Scaler(training.mean(0),np.maximum(training.std(0),1e-6),clip)
    scaled=scaler.transform(values)
    segments={}
    for label,a,b in zip(['train','val','test'],cuts[:-1],cuts[1:]):
        if b-a<=horizon: raise ValueError(f'{label} split too short for horizon')
        segments[label]=Segment(label,scaled[a:b],values[a:b],dates.iloc[a:b].to_numpy(),a,lookback,horizon)
    info={'dataset':name, 'sha256':sha256(path),'columns':list(frame.columns), 'p':values.shape[1],
          'split':split,'boundaries':cuts,'lookback':lookback,'horizon':horizon,
          'max_channels':max_channels,'missing_policy':'causal forward fill, drop leading incomplete rows',
          'reset_policy':'each split has zero input padding and zero memory/controller state',
          'label_policy':'y[t+horizon] entirely within the same split',
          'scaler':scaler.to_dict(), 'clipped_fraction_by_split':{}}
    standardized=(values-scaler.mean)/scaler.std
    for label,a,b in zip(['train','val','test'],cuts[:-1],cuts[1:]):
        info['clipped_fraction_by_split'][label]=float((np.abs(standardized[a:b])>clip).mean())
    source=path.with_suffix('.source.json')
    if source.exists(): info['source']=json.loads(source.read_text(encoding='utf-8'))
    return segments,scaler,info


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--datasets',nargs='+',default=['etth1','exchange_rate','illness','weather'])
    p.add_argument('--root',default='data')
    p.add_argument('--refresh',action='store_true')
    a=p.parse_args()
    for name in a.datasets:
        print(download(name,a.root,a.refresh),flush=True)
if __name__=='__main__': main()

from __future__ import annotations
import csv
import hashlib
import json
import os
import platform
import random
import subprocess
from pathlib import Path
import numpy as np


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    def encode(x):
        if isinstance(x, np.ndarray): return x.tolist()
        if isinstance(x, np.generic): return x.item()
        if isinstance(x, Path): return str(x)
        raise TypeError(type(x).__name__)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=encode, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''): h.update(chunk)
    return h.hexdigest()


def environment():
    import torch
    versions = {}
    from importlib.metadata import version, PackageNotFoundError
    for p in ['torch','numpy','pandas','scipy','matplotlib','pytest','einops']:
        try: versions[p] = version(p)
        except PackageNotFoundError: versions[p] = None
    try: commit = subprocess.check_output(['git','rev-parse','HEAD'], stderr=subprocess.DEVNULL, text=True).strip()
    except (subprocess.SubprocessError, FileNotFoundError): commit = None
    return {'python':platform.python_version(), 'platform':platform.platform(), 'versions':versions,
            'torch_cuda':torch.version.cuda, 'cuda_available':torch.cuda.is_available(),
            'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, 'git_commit':commit,
            'cuda_launch_blocking':os.getenv('CUDA_LAUNCH_BLOCKING'),
            'cublas_workspace_config':os.getenv('CUBLAS_WORKSPACE_CONFIG'),
            'blas_thread_environment':{name:os.getenv(name) for name in
                ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS')},
            'threads':torch.get_num_threads()}


def seed_everything(seed: int, debug: bool = True, threads: int = 1):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    if debug: os.environ.setdefault('CUDA_LAUNCH_BLOCKING', '1')
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    return [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(6)]


class CSVLogger:
    def __init__(self, path, fields):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = self.path.open('w', newline='', encoding='utf-8')
        self.writer = csv.DictWriter(self.handle, fieldnames=fields, extrasaction='ignore')
        self.writer.writeheader()
        self.fields = fields
    def write(self, row):
        self.writer.writerow(row)
        self.handle.flush()
    def close(self): self.handle.close()


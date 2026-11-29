"""Pinned Solar Energy ingestion, retaining every channel and nighttime zero."""
import argparse
import base64
import gzip
import hashlib
import io
import json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import requests

REVISION = '7f402f185cc2435b5e66aed13a3b560ed142e023'
BLOB = '08a1f235546b3708309ff4fb544a54bb82e4f5e7'
ARCHIVE_SHA256 = '1ae9329c3e1032acbb8dd080bfc397c44507006812a715d2788f172820489a1c'
RAW_URL = f'https://raw.githubusercontent.com/laiguokun/multivariate-time-series-data/{REVISION}/solar-energy/solar_AL.txt.gz'
API_URL = f'https://api.github.com/repos/laiguokun/multivariate-time-series-data/git/blobs/{BLOB}'


def parse(content, expected_shape=(52560, 137)):
    text = gzip.decompress(content).decode('ascii')
    values = np.loadtxt(io.StringIO(text), delimiter=',', ndmin=2)
    if values.shape != expected_shape or not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError('Unexpected Solar Energy shape, missing values or negative power')
    lines = text.splitlines()
    if len(lines) != expected_shape[0] or any(len(line.split(',')) != expected_shape[1] for line in lines):
        raise ValueError('Unexpected raw row layout')
    header = 'date,'+','.join(f'plant_{j:03d}' for j in range(expected_shape[1]))
    # The source contains ordered rows, not timestamp strings. Row IDs are honest
    # identifiers; no invented calendar/timezone values enter the model.
    csv = header+'\n'+''.join(f'step_{i:06d},'+line+'\n' for i, line in enumerate(lines))
    return csv.encode('ascii'), values


def prepare(root, raw_file=None):
    root = Path(root).resolve()
    path = root/'solar_energy.csv'
    sidecar = path.with_suffix('.source.json')
    if path.exists() or sidecar.exists():
        raise FileExistsError('Use a fresh data destination or the existing verified dataset')
    if raw_file:
        content = Path(raw_file).read_bytes()
    else:
        response = requests.get(API_URL, timeout=(15, 120), headers={'User-Agent': 'ReMemTree-research'})
        response.raise_for_status()
        blob = response.json()
        if blob.get('sha') != BLOB or blob.get('encoding') != 'base64':
            raise ValueError('Unexpected GitHub blob response')
        content = base64.b64decode(blob['content'])
    archive_hash = hashlib.sha256(content).hexdigest()
    if archive_hash != ARCHIVE_SHA256:
        raise ValueError('Pinned raw archive hash mismatch')
    csv_bytes, values = parse(content)
    raw_relative = Path('raw/solar')/f'{ARCHIVE_SHA256}.txt.gz'
    raw_path = root/raw_relative
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    if raw_path.exists() and raw_path.read_bytes() != content:
        raise FileExistsError(raw_path)
    if not raw_path.exists():
        raw_path.write_bytes(content)
    path.write_bytes(csv_bytes)
    meta = {'dataset': 'solar_energy', 'domain': 'solar_power', 'frequency': '10 minutes',
            'rows': values.shape[0], 'channels': values.shape[1], 'sha256': hashlib.sha256(csv_bytes).hexdigest(),
            'sources': [{'repository': 'https://github.com/laiguokun/multivariate-time-series-data',
                         'repository_revision': REVISION, 'url': RAW_URL, 'blob_sha1': BLOB}],
            'raw_archive': {'path': raw_relative.as_posix(), 'sha256': archive_hash, 'bytes': len(content)},
            'retrieved_utc': datetime.now(timezone.utc).isoformat(),
            'preprocessing': 'Preserve all ordered numeric rows and 137 columns; no resampling, filtering, imputation or nighttime removal.',
            'date_column': 'Synthetic sequential row identifiers; source file contains no timestamps. No calendar features are used.',
            'column_order': [f'plant_{j:03d}' for j in range(values.shape[1])],
            'zero_cells': int(np.count_nonzero(values == 0)), 'nonfinite_cells': 0,
            'license_note': 'Source dataset terms apply. Raw data are excluded from Git; keep upstream attribution.'}
    sidecar.write_text(json.dumps(meta, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({k: meta[k] for k in ('dataset', 'rows', 'channels', 'sha256', 'zero_cells')}), flush=True)
    return path


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root', required=True)
    p.add_argument('--raw-file')
    a = p.parse_args()
    prepare(a.root, a.raw_file)

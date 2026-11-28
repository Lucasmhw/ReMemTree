"""Archive existing experiment evidence with hashes; never include credentials or environments."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
from pathlib import Path
import tarfile
from rememtree.utils import save_json, sha256


def package(output):
    root = Path(__file__).resolve().parents[1]
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f'Archive already exists: {output}')
    if output.is_relative_to(root):
        raise ValueError('Place the archive outside the repository to avoid recursive inclusion')
    files = []
    for name in ('results', 'logs', 'reports', 'figures'):
        directory = root/name
        if directory.exists():
            for path in sorted(directory.rglob('*')):
                if path.is_symlink():
                    raise ValueError(f'Refusing a symlink in research artifacts: {path}')
                if path.is_file() and path.name != 'artifact_bundle_manifest.json':
                    files.append(path)
    if not any(path.name == 'metrics.json' for path in files):
        raise ValueError('No real experiment metrics found')
    manifest = root/'reports/artifact_bundle_manifest.json'
    records = {path.relative_to(root).as_posix():
               {'bytes': path.stat().st_size, 'sha256': sha256(path)} for path in files}
    save_json(manifest, {'created_utc': datetime.now(timezone.utc).isoformat(),
                        'files': records, 'file_count': len(records),
                        'uncompressed_bytes': sum(item['bytes'] for item in records.values()),
                        'scope': 'Existing experimental evidence only. Source, data and pretrained assets have separate pinned identities.'})
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix+'.partial')
    if temporary.exists():
        raise FileExistsError(f'Partial archive retained for inspection: {temporary}')
    with tarfile.open(temporary, 'w:gz', compresslevel=4) as archive:
        for path in [*files, manifest]:
            archive.add(path, arcname=path.relative_to(root).as_posix(), recursive=False)
    temporary.replace(output)
    identity = {'archive': str(output), 'bytes': output.stat().st_size,
                'sha256': sha256(output), 'manifest_sha256': sha256(manifest), 'files': len(files)+1}
    save_json(output.with_suffix(output.suffix+'.json'), identity)
    print(identity)
    return identity


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    package(parser.parse_args().output)

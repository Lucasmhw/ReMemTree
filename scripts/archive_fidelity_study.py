"""Seal completed CPU evidence plus all retained GPU attempts and exact sources."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import tarfile
from rememtree.utils import sha256


def pack(project, archive, receipt):
    project, archive, receipt = map(Path, (project, archive, receipt))
    temporary = archive.with_suffix(archive.suffix+'.tmp')
    if any(p.exists() for p in (archive, receipt, temporary)):
        raise FileExistsError('Fresh archive paths required')
    read = lambda p: json.loads(Path(p).read_text(encoding='utf-8'))
    verified = read(project/'reports/fidelity_results/independent_verification.json')
    if not verified['passed'] or verified['training_runs'] != 84 or verified['evaluations'] != 54:
        raise ValueError('Completed independent verification required')
    sources = {}
    for phase in (6, 7, 8):
        for name, digest in read(project/f'results/phase{phase}/study/plan.json')['source_sha256'].items():
            if name in sources and sources[name] != digest:
                raise ValueError('Source revisions need separate snapshots')
            if sha256(project/name) != digest:
                raise ValueError('Frozen source differs')
            sources[name] = digest
    for name in ('scripts/check_spectrum_recovery.py', 'scripts/evaluate_spectrum_study.py', 'scripts/evaluate_fidelity_search.py',
                 'scripts/predict_spectrum.py', 'scripts/plot_robust_studies.py', 'scripts/publish_fidelity_report.py',
                 'scripts/verify_robust_artifacts.py', 'scripts/archive_fidelity_study.py', 'scripts/restore_fidelity_artifacts.py',
                 'docs/FIDELITY_REPRODUCTION.md'):
        sources[name] = sha256(project/name)
    inputs = {}
    for relative in ('results/phase6', 'results/phase7', 'results/phase8', 'reports/fidelity_results', 'docs/assets/phase8'):
        for path in (project/relative).rglob('*'):
            if path.is_file(): inputs[path.relative_to(project).as_posix()] = path
    for name in ('results/cpu_execution_amendment.json', 'docs/FIDELITY_RESULTS.md'):
        inputs[name] = project/name
    for name in sources:
        inputs['snapshot_source/'+name] = project/name
    for ds in ('illness', 'weather_clean', 'etth1', 'exchange_rate', 'ecb_fx8', 'etth2'):
        for suffix in ('.csv', '.source.json'):
            inputs['snapshot_data/'+ds+suffix] = project/'data'/(ds+suffix)
    files = {name: {'sha256': sha256(path), 'bytes': path.stat().st_size} for name, path in inputs.items()}
    manifest = {'files': files, 'source_sha256': sources, 'scope': '84 completed CPU jobs, 54 tests, and retained interrupted GPU studies',
                'training_plan_sha256': sha256(project/'results/phase8/study/plan.json'),
                'evaluation_plan_sha256': sha256(project/'results/phase8/evaluation/plan.json')}
    raw = json.dumps(manifest, sort_keys=True, indent=2).encode('utf-8')
    with tarfile.open(temporary, 'w:gz', compresslevel=6) as tar:
        for name, path in sorted(inputs.items()):
            tar.add(path, arcname=name, recursive=False)
        info = tarfile.TarInfo('ARTIFACT_MANIFEST.json')
        info.size = len(raw)
        tar.addfile(info, io.BytesIO(raw))
    with tarfile.open(temporary, 'r:gz') as tar:
        for member in tar.getmembers():
            if member.name == 'ARTIFACT_MANIFEST.json': continue
            if not member.isfile(): raise ValueError('Nonregular archive member')
            digest = hashlib.sha256()
            size = 0
            with tar.extractfile(member) as handle:
                for block in iter(lambda: handle.read(1024*1024), b''):
                    digest.update(block)
                    size += len(block)
            if digest.hexdigest() != files[member.name]['sha256'] or size != files[member.name]['bytes']:
                raise ValueError('Archive self-check failed')
    temporary.rename(archive)
    result = {'archive_name': archive.name, 'archive_bytes': archive.stat().st_size, 'archive_sha256': sha256(archive),
              'manifest_sha256': hashlib.sha256(raw).hexdigest(), 'file_count': len(files),
              'uncompressed_bytes': sum(v['bytes'] for v in files.values()), 'archive_verified': True,
              'source_sha256': sources, 'producer_sha256': sha256(__file__)}
    with receipt.open('x', encoding='utf-8') as handle: json.dump(result, handle, indent=2)
    print(json.dumps({k: v for k, v in result.items() if k != 'source_sha256'}, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--project', default='.')
    p.add_argument('--archive', required=True)
    p.add_argument('--receipt', required=True)
    a = p.parse_args()
    pack(a.project, a.archive, a.receipt)

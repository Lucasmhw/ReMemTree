"""Seal all Solar runs, predictions, plots, source bytes and canonical data."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import tarfile
from rememtree.utils import sha256


def pack(project, archive, receipt):
    project, archive, receipt = map(lambda p: Path(p).resolve(), (project, archive, receipt))
    temporary = archive.with_suffix(archive.suffix+'.tmp')
    if any(p.exists() for p in (archive, receipt, temporary)): raise FileExistsError('Fresh archive paths required')
    read = lambda p: json.loads(Path(p).read_text(encoding='utf-8'))
    audit = read(project/'reports/solar_results/independent_verification.json')
    if not audit['passed'] or audit['training_runs'] != 46 or audit['evaluations'] != 24:
        raise ValueError('Completed independent verification required')
    sources = read(project/'results/phase9/study/plan.json')['source_sha256'].copy()
    for name, expected in sources.items():
        if sha256(project/name) != expected: raise ValueError('Frozen source changed: '+name)
    for name in ('scripts/evaluate_solar_study.py', 'scripts/evaluate_spectrum_study.py', 'scripts/check_solar_recovery.py',
                 'scripts/check_spectrum_recovery.py', 'scripts/verify_solar_artifacts.py', 'scripts/plot_solar_study.py',
                 'scripts/predict_spectrum.py', 'scripts/publish_solar_report.py', 'scripts/archive_solar_study.py',
                 'scripts/restore_solar_artifacts.py', 'scripts/check_solar_portability.py',
                 'scripts/run_spectrum_study.py', 'docs/SOLAR_REPRODUCTION.md'):
        sources[name] = sha256(project/name)
    files = {}
    for relative in ('results/phase9', 'reports/solar_results', 'docs/assets/phase9'):
        for path in (project/relative).rglob('*'):
            if path.is_symlink(): raise ValueError('Unexpected artifact link')
            name = path.relative_to(project).as_posix()
            # The orchestration status and archive log are still being written.
            if name in {'results/phase9/delivery_status.json', 'results/phase9/delivery_logs/06.log'}: continue
            if path.is_file(): files[name] = path
    for name in ('docs/SOLAR_RESULTS.md', 'reports/solar_device_benchmark.json'):
        files[name] = project/name
    for name in sources: files['solar_snapshot/source/'+name] = project/name
    for suffix in ('.csv', '.source.json'):
        files['solar_snapshot/data/solar_energy'+suffix] = project/'data'/('solar_energy'+suffix)
    sidecar = read(project/'data/solar_energy.source.json')
    raw = sidecar['raw_archive']['path']
    if sha256(project/'data'/raw) != sidecar['raw_archive']['sha256']: raise ValueError('Canonical raw data changed')
    files['solar_snapshot/data/'+raw] = project/'data'/raw
    records = {name: {'sha256': sha256(path), 'bytes': path.stat().st_size} for name, path in files.items()}
    manifest = {'files': records, 'source_sha256': sources, 'scope': '46 Solar trainings, all 24 tests, every candidate and 13 figure families',
                'transient_exclusions': ['results/phase9/delivery_status.json', 'results/phase9/delivery_logs/06.log'],
                'training_plan_sha256': sha256(project/'results/phase9/study/plan.json'),
                'evaluation_plan_sha256': sha256(project/'results/phase9/evaluation/plan.json')}
    raw_manifest = json.dumps(manifest, indent=2, sort_keys=True).encode('utf-8')
    with tarfile.open(temporary, 'w:gz', compresslevel=6) as tar:
        for name, path in sorted(files.items()): tar.add(path, arcname=name, recursive=False)
        member = tarfile.TarInfo('ARTIFACT_MANIFEST.json'); member.size = len(raw_manifest)
        tar.addfile(member, io.BytesIO(raw_manifest))
    with tarfile.open(temporary, 'r:gz') as tar:
        names = []
        for member in tar:
            names.append(member.name)
            if not member.isfile(): raise ValueError('Only regular members allowed')
            h = hashlib.sha256(); size = 0
            with tar.extractfile(member) as handle:
                for block in iter(lambda: handle.read(1024*1024), b''): h.update(block); size += len(block)
            expected = {'bytes': len(raw_manifest), 'sha256': hashlib.sha256(raw_manifest).hexdigest()} if member.name == 'ARTIFACT_MANIFEST.json' else records[member.name]
            if size != expected['bytes'] or h.hexdigest() != expected['sha256']: raise ValueError('Archive self-check failed')
        if set(names) != set(records)|{'ARTIFACT_MANIFEST.json'} or len(names) != len(set(names)):
            raise ValueError('Archive membership differs')
    temporary.rename(archive)
    result = {'archive_name': archive.name, 'archive_bytes': archive.stat().st_size, 'archive_sha256': sha256(archive),
              'manifest_sha256': hashlib.sha256(raw_manifest).hexdigest(), 'file_count': len(records),
              'uncompressed_bytes': sum(r['bytes'] for r in records.values()), 'archive_verified': True,
              'source_sha256': sources, 'producer_sha256': sha256(__file__)}
    with receipt.open('x', encoding='utf-8') as handle: json.dump(result, handle, indent=2)
    print(json.dumps({k:v for k,v in result.items() if k != 'source_sha256'}, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--project', default='.'); p.add_argument('--archive', required=True)
    p.add_argument('--receipt', required=True); a = p.parse_args(); pack(a.project, a.archive, a.receipt)

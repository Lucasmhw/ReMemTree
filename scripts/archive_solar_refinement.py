"""Seal every Solar refinement run and exact fixed comparator dependency."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import tarfile
from rememtree.utils import sha256


def pack(project, archive, receipt):
    project, archive, receipt = [Path(p).resolve() for p in (project, archive, receipt)]
    temporary = archive.with_suffix(archive.suffix+'.tmp')
    if any(p.exists() for p in (archive, receipt, temporary)): raise FileExistsError('Fresh destinations required')
    read = lambda p: json.loads(Path(p).read_text(encoding='utf-8'))
    root = project/'results/phase14'
    audit = read(root/'independent_verification.json')
    if not audit['passed'] or audit['new_checkpoint_evaluations'] != 12: raise ValueError('Complete independent verification required')
    plan = read(root/'study/plan.json'); test = read(root/'evaluation/plan.json')
    sources = plan['source_sha256'].copy(); files = {}
    for name, expected in sources.items():
        if sha256(project/name) != expected: raise ValueError('Frozen source changed: '+name)
    for relative in ('results/phase14', 'reports/solar_refinement', 'docs/assets/phase14'):
        for path in (project/relative).rglob('*'):
            if path.is_symlink(): raise ValueError('Unexpected artifact link')
            if path.is_file(): files[path.relative_to(project).as_posix()] = path
    for name in ('scripts/verify_solar_refinement.py', 'scripts/audit_solar_refinement.py', 'scripts/evaluate_solar_refinement.py',
                 'scripts/predict_solar_refinement.py', 'scripts/publish_solar_refinement.py', 'scripts/archive_solar_refinement.py',
                 'docs/SOLAR_REFINEMENT_REPRODUCTION.md', 'scripts/restore_solar_artifacts.py', 'tests/test_solar_refinement.py',
                 'scripts/audit_exchange_readout.py', 'scripts/evaluate_exchange_pooling.py', 'scripts/run_exchange_pooling.py',
                 'scripts/publish_exchange_feedback.py', 'scripts/run_solar_study.py', 'scripts/run_spectrum_study.py',
                 'scripts/evaluate_spectrum_study.py', 'scripts/evaluate_solar_study.py'):
        sources[name] = sha256(project/name)
    for name in sources: files['solar_refinement_snapshot/source/'+name] = project/name
    dependencies = set(plan['files_sha256']) | set(test['files_sha256'])
    dependencies.update(r['checkpoint'] for r in plan['parents'])
    dependencies.update(r['checkpoint'] for r in test['derived'])
    for name in dependencies:
        path = Path(name).resolve()
        if not path.is_relative_to(project): raise ValueError('Dependency outside project: '+name)
        files[path.relative_to(project).as_posix()] = path
    files['docs/SOLAR_REFINEMENT_RESULTS.md'] = project/'docs/SOLAR_REFINEMENT_RESULTS.md'
    data_root = Path(plan['data_root'])
    for suffix in ('.csv', '.source.json'):
        path = data_root/('solar_energy'+suffix); files['solar_refinement_snapshot/data/'+path.name] = path
    sidecar = read(data_root/'solar_energy.source.json')
    path = data_root/sidecar['raw_archive']['path']
    if sha256(path) != sidecar['raw_archive']['sha256']: raise ValueError('Canonical raw data differs')
    files['solar_refinement_snapshot/data/'+sidecar['raw_archive']['path']] = path
    records = {name: dict(sha256=sha256(p), bytes=p.stat().st_size) for name, p in files.items()}
    manifest = dict(files=records, source_sha256=sources,
        scope='12 Solar fine-tuning runs, 12 new checkpoint tests, 36 derived comparator records, exact original dependencies, all figures and source/data snapshots',
        training_plan_sha256=sha256(root/'study/plan.json'), evaluation_plan_sha256=sha256(root/'evaluation/plan.json'))
    raw = json.dumps(manifest, indent=2, sort_keys=True).encode('utf-8')
    with tarfile.open(temporary, 'w:gz', compresslevel=6) as tar:
        for name, path in sorted(files.items()): tar.add(path, arcname=name, recursive=False)
        member = tarfile.TarInfo('ARTIFACT_MANIFEST.json'); member.size = len(raw); tar.addfile(member, io.BytesIO(raw))
    with tarfile.open(temporary, 'r:gz') as tar:
        members = tar.getmembers(); names = [m.name for m in members]
        if len(names) != len(set(names)) or set(names) != set(records)|{'ARTIFACT_MANIFEST.json'}: raise ValueError('Membership differs')
        for member in members:
            if not member.isfile(): raise ValueError('Only regular files allowed')
            expected = dict(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest()) if member.name == 'ARTIFACT_MANIFEST.json' else records[member.name]
            h = hashlib.sha256(); size = 0
            with tar.extractfile(member) as handle:
                for block in iter(lambda: handle.read(1024*1024), b''): h.update(block); size += len(block)
            if h.hexdigest() != expected['sha256'] or size != expected['bytes']: raise ValueError('Archived content differs')
    temporary.rename(archive)
    result = dict(archive_name=archive.name, archive_bytes=archive.stat().st_size, archive_sha256=sha256(archive),
        manifest_sha256=hashlib.sha256(raw).hexdigest(), file_count=len(records), uncompressed_bytes=sum(r['bytes'] for r in records.values()),
        archive_verified=True, source_sha256=sources, producer_sha256=sha256(__file__))
    with receipt.open('x', encoding='utf-8') as handle: json.dump(result, handle, indent=2)
    print({k: v for k, v in result.items() if k != 'source_sha256'})


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--project', default='.'); p.add_argument('--archive', required=True)
    p.add_argument('--receipt', required=True); a = p.parse_args(); pack(a.project, a.archive, a.receipt)

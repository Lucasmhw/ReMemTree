"""Seal every Exchange candidate, training, test and diagnostic with exact bytes."""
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
    audit = read(project/'reports/exchange_pooling/independent_verification.json')
    if not audit['passed'] or audit['training_runs'] != 23 or audit['evaluations'] != 12: raise ValueError('Complete independent verification required')
    plan = read(project/'results/phase10/study/plan.json'); sources = plan['source_sha256'].copy()
    for name, expected in sources.items():
        if sha256(project/name) != expected: raise ValueError('Frozen source changed')
    for name in ('scripts/evaluate_exchange_pooling.py', 'scripts/verify_exchange_pooling.py', 'scripts/publish_exchange_pooling.py',
                 'scripts/archive_exchange_pooling.py', 'scripts/check_exchange_portability.py', 'scripts/diagnose_exchange_reference.py', 'scripts/restore_solar_artifacts.py',
                 'scripts/predict_spectrum.py', 'scripts/evaluate_spectrum_study.py', 'scripts/run_spectrum_study.py',
                 'scripts/run_solar_study.py', 'src/rememtree/train_spectrum.py', 'docs/EXCHANGE_POOLING_REPRODUCTION.md',
                 'reports/fidelity_results/comparisons.csv', 'reports/fidelity_results/aggregate.csv'):
        sources[name] = sha256(project/name)
    files = {}
    for relative in ('results/phase10', 'reports/exchange_pooling', 'docs/assets/phase10'):
        for p in (project/relative).rglob('*'):
            if p.is_symlink(): raise ValueError('Unexpected artifact link')
            if p.is_file(): files[p.relative_to(project).as_posix()] = p
    files['docs/EXCHANGE_POOLING_RESULTS.md'] = project/'docs/EXCHANGE_POOLING_RESULTS.md'
    for name in sources: files['exchange_snapshot/source/'+name] = project/name
    for suffix in ('.csv', '.source.json'):
        p = Path(plan['data_root'])/('exchange_rate'+suffix)
        files['exchange_snapshot/data/'+p.name] = p
    records = {name: dict(sha256=sha256(p), bytes=p.stat().st_size) for name, p in files.items()}
    manifest = dict(files=records, source_sha256=sources, scope='All 256 rolling reference candidates, 23 trainings, 12 tests and six figure families',
        training_plan_sha256=sha256(project/'results/phase10/study/plan.json'), evaluation_plan_sha256=sha256(project/'results/phase10/evaluation/plan.json'))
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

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
    sources = {}; files = {}
    for phase in (13, 15):
        root = project/f'results/phase{phase}'
        audit = read(root/'independent_verification.json')
        if not audit['passed'] or audit['evaluations'] != (12 if phase == 13 else 9): raise ValueError('Independent verification required')
        plan = read(root/'study/plan.json')
        for name, expected in plan['source_sha256'].items():
            if sha256(project/name) != expected: raise ValueError('Frozen source changed: '+name)
            sources[name] = expected
        for relative in (f'results/phase{phase}', f'reports/exchange_feedback_phase{phase}', f'docs/assets/phase{phase}'):
            for path in (project/relative).rglob('*'):
                if path.is_symlink(): raise ValueError('Unexpected artifact link')
                if path.is_file(): files[path.relative_to(project).as_posix()] = path
        name = f'docs/EXCHANGE_FEEDBACK_PHASE{phase}_RESULTS.md'; files[name] = project/name
    for name in ('scripts/audit_exchange_innovation.py', 'scripts/audit_exchange_feedback_gate.py', 'scripts/evaluate_exchange_innovation.py', 'scripts/evaluate_exchange_feedback_gate.py', 'scripts/verify_exchange_feedback.py', 'scripts/predict_feedback.py', 'scripts/publish_exchange_feedback.py', 'scripts/archive_exchange_feedback.py', 'scripts/finalize_innovation_checkpoints.py', 'scripts/run_exchange_innovation_v2.py', 'docs/EXCHANGE_FEEDBACK_REPRODUCTION.md', 'tests/test_feedback_gate.py', 'tests/test_innovation.py', 'scripts/audit_exchange_readout.py', 'scripts/audit_exchange_robust.py',
                 'scripts/evaluate_exchange_readout.py', 'scripts/evaluate_exchange_robust.py',
                 'scripts/verify_exchange_readouts.py', 'scripts/publish_exchange_readouts.py',
                 'scripts/archive_exchange_readouts.py', 'scripts/restore_solar_artifacts.py',
                 'scripts/evaluate_exchange_pooling.py', 'scripts/run_exchange_pooling.py',
                 'scripts/evaluate_spectrum_study.py', 'scripts/run_spectrum_study.py',
                 'scripts/run_solar_study.py', 'scripts/predict_spectrum.py',
                 'docs/EXCHANGE_READOUT_REPRODUCTION.md', 'tests/test_robust_readout.py', 'tests/test_readout_refit.py'):
        sources[name] = sha256(project/name)
    for name in sources: files['feedback_snapshot/source/'+name] = project/name
    for phase, field in ((13, 'controls'), (15, 'providers')):
        parent_plan = read(project/f'results/phase{phase}/study/plan.json')
        for parent in parent_plan['parents']:
            for row in parent[field]:
                checkpoint = Path(row['checkpoint'])
                if not checkpoint.is_relative_to(project): raise ValueError('Parent outside project')
                for path in checkpoint.parent.iterdir():
                    if path.is_file(): files[path.relative_to(project).as_posix()] = path
    for name in ('reports/exchange_pooling/aggregate.csv', 'reports/exchange_pooling/comparisons.csv',
                 'reports/exchange_pooling/independent_verification.json',
                 'results/phase10/evaluation/Spectrum-pooled/reference/20261130/predictions.npz'):
        files[name] = project/name
    data_root = Path(read(project/'results/phase10/study/plan.json')['data_root'])
    for suffix in ('.csv', '.source.json'):
        path = data_root/('exchange_rate'+suffix); files['feedback_snapshot/data/'+path.name] = path
    records = {name: dict(sha256=sha256(p), bytes=p.stat().st_size) for name, p in files.items()}
    manifest = dict(files=records, source_sha256=sources, scope='All 228 innovation and 444 signed-gate validation artifacts, 21 tests, fixed parent checkpoints, complete figures and exact source/data snapshots',
        training_plan_sha256={str(p): sha256(project/f'results/phase{p}/study/plan.json') for p in (13, 15)}, evaluation_plan_sha256={str(p): sha256(project/f'results/phase{p}/evaluation/plan.json') for p in (13, 15)})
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

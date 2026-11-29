"""Create a self-checked archive of completed phase-five experiment artifacts."""
import argparse,hashlib,io,json,tarfile
from pathlib import Path

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def pack(project,archive,receipt):
    project=Path(project).resolve();archive=Path(archive).resolve();receipt=Path(receipt).resolve()
    temporary=archive.with_suffix(archive.suffix+'.tmp')
    if any(p.exists() for p in [archive,receipt,temporary]):raise FileExistsError('Archive/receipt/staging file exists')
    phase=project/'results/phase5';study=phase/'study';evaluation=phase/'evaluation'
    training=json.loads((study/'plan.json').read_text());ep=json.loads((evaluation/'plan.json').read_text())
    completed=json.loads((evaluation/'complete.json').read_text())
    verified=json.loads((project/'reports/context_results/independent_verification.json').read_text())
    assert (study/'all_complete.json').is_file() and completed['completed']==96 and verified['passed']
    assert verified['evaluation_plan_sha256']==digest(evaluation/'plan.json')
    sources=dict(training['source_sha256'])
    for name in ['scripts/evaluate_context_study.py','scripts/plot_context_study.py','scripts/verify_context_artifacts.py',
                 'scripts/predict_context.py','scripts/publish_context_report.py','scripts/check_context_portability.py',
                 'scripts/check_context_recovery.py','scripts/check_context_test_portability.py',
                 'scripts/probe_context_reference.py','scripts/probe_ili_history.py',
                 'scripts/archive_context_study.py','scripts/restore_context_artifacts.py',
                 'docs/CONTEXT_MODEL.md','docs/CONTEXT_REPRODUCTION.md']:
        sources[name]=digest(project/name)
    for name,value in training['source_sha256'].items():assert digest(project/name)==value
    assert digest(project/'scripts/evaluate_context_study.py')==ep['source_sha256']
    paths={}
    roots=['results/phase5','logs/phase5','figures/phase5','reports/context_results','docs/assets/phase5',
           'docs/CONTEXT_RESULTS.md','reports/phase5_portability.json','reports/phase5_test_portability.json']
    if (project/'figures/phase5_reviewed').exists():roots.append('figures/phase5_reviewed')
    if (project/'figures/phase5_final').exists():roots.append('figures/phase5_final')
    for name in roots:
        root=project/name;assert root.exists(),name
        candidates=[root] if root.is_file() else sorted(root.rglob('*'))
        for path in candidates:
            if path.is_symlink():raise ValueError('Unexpected artifact symlink')
            if path.is_file():
                assert path.resolve().is_relative_to(project)
                paths[path.relative_to(project).as_posix()]=path
    for ds in training['datasets']:
        data_root=Path(training['tasks'][ds]['candidates'][0]['data_root']).resolve()
        for suffix in ['.csv','.source.json']:
            path=(data_root/(ds+suffix)).resolve();assert path.is_relative_to(data_root) and path.is_file()
            assert digest(path)==training['evidence_sha256'][str(path)]
            paths['snapshot_data/'+path.name]=path
    # Preserve the exact implementation bytes as well as binding their hashes.
    for name in sources:paths['snapshot_source/'+name]=project/name
    files={name:{'bytes':path.stat().st_size,'sha256':digest(path)} for name,path in sorted(paths.items())}
    metadata={'format_version':1,'files':files,'source_sha256':sources,'producer_sha256':digest(__file__),
        'training_plan_sha256':digest(study/'plan.json'),'evaluation_plan_sha256':digest(evaluation/'plan.json'),
        'contents':'All candidate/selected weights and logs, predictions, data and implementation snapshots, diagnostics, publication tables and figures',
        'scope':'Continued development on previously observed tests; all outcomes retained'}
    raw=json.dumps(metadata,indent=2,ensure_ascii=False).encode('utf-8')
    with tarfile.open(temporary,'x:gz',compresslevel=5) as tar:
        for name,path in sorted(paths.items()):tar.add(path,arcname=name,recursive=False)
        info=tarfile.TarInfo('ARTIFACT_MANIFEST.json');info.size=len(raw);tar.addfile(info,io.BytesIO(raw))
    for name,path in paths.items():
        if digest(path)!=files[name]['sha256']:raise ValueError('Artifact changed during capture: '+name)
    with tarfile.open(temporary,'r:gz') as tar:
        members=tar.getmembers();assert len(members)==len(files)+1
        assert tar.extractfile('ARTIFACT_MANIFEST.json').read()==raw
        for member in members:
            assert member.isfile()
            if member.name=='ARTIFACT_MANIFEST.json':continue
            h=hashlib.sha256();size=0
            with tar.extractfile(member) as f:
                for block in iter(lambda:f.read(1024*1024),b''):h.update(block);size+=len(block)
            assert h.hexdigest()==files[member.name]['sha256'] and size==files[member.name]['bytes']
    if archive.exists():raise FileExistsError('Archive appeared during capture')
    temporary.rename(archive)
    result={'archive_name':archive.name,'archive_bytes':archive.stat().st_size,'archive_sha256':digest(archive),
        'manifest_sha256':hashlib.sha256(raw).hexdigest(),'file_count':len(files),
        'uncompressed_bytes':sum(v['bytes'] for v in files.values()),'data_snapshots':training['datasets'],
        'training_plan_sha256':metadata['training_plan_sha256'],'evaluation_plan_sha256':metadata['evaluation_plan_sha256'],
        'source_sha256':sources,'archive_verified':True,'producer_sha256':digest(__file__)}
    with receipt.open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
    print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--project',required=True);parser.add_argument('--archive',required=True);parser.add_argument('--receipt',required=True)
    a=parser.parse_args();pack(a.project,a.archive,a.receipt)

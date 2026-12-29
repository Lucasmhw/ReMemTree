"""Verify and restore the CPU multi-fidelity archive without overwriting different files."""
import argparse,hashlib,json,tarfile
from pathlib import Path,PurePosixPath

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def safe_target(project,name):
    path=PurePosixPath(name)
    if path.is_absolute() or '..' in path.parts or '\\' in name or ':' in name:
        raise ValueError('Unsafe archive/source path')
    target=(project/name).resolve()
    if not target.is_relative_to(project):raise ValueError('Archive target escapes project')
    return target

def restore(archive,identity,project,receipt):
    archive,identity,project,receipt=map(Path,[archive,identity,project,receipt]);project=project.resolve();receipt=receipt.resolve()
    if not receipt.is_relative_to(project) or receipt.exists():raise ValueError('Choose a fresh receipt inside the project')
    expected=json.loads(identity.read_text(encoding='utf-8'))
    if digest(archive)!=expected['archive_sha256'] or archive.stat().st_size!=expected['archive_bytes']:
        raise ValueError('Archive identity mismatch')
    written=0;reused=0
    with tarfile.open(archive,'r:gz') as tar:
        members=tar.getmembers();names=[m.name for m in members]
        if len(set(names))!=len(names):raise ValueError('Duplicate archive members')
        if not tar.getmember('ARTIFACT_MANIFEST.json').isfile():raise ValueError('Manifest must be a regular file')
        raw=tar.extractfile('ARTIFACT_MANIFEST.json').read()
        if hashlib.sha256(raw).hexdigest()!=expected['manifest_sha256']:raise ValueError('Manifest mismatch')
        manifest=json.loads(raw);files=manifest['files']
        if set(names)!=set(files)|{'ARTIFACT_MANIFEST.json'} or len(files)!=expected['file_count']:
            raise ValueError('Archive file set mismatch')
        for name,value in manifest['source_sha256'].items():
            if digest(safe_target(project,name))!=value:raise ValueError('Use the matching source checkout: '+name)
        targets={}
        for member in members:
            if member.name=='ARTIFACT_MANIFEST.json':continue
            if not member.isfile():raise ValueError('Archive members must be regular files')
            target=safe_target(project,member.name)
            if target in {receipt,project/'reports/phase8_archive_manifest.json'}:raise ValueError('Reserved receipt path in archive')
            if target.exists() and (not target.is_file() or digest(target)!=files[member.name]['sha256']):
                raise FileExistsError('Different existing target preserved: '+str(target))
            targets[member.name]=target
        if len(set(targets.values()))!=len(targets):raise ValueError('Aliased archive targets')
        # All targets have been checked before any extracted file is written.
        for member in members:
            if member.name=='ARTIFACT_MANIFEST.json':continue
            target=targets[member.name];info=files[member.name]
            h=hashlib.sha256();size=0
            if target.exists():
                reused+=1
                with tar.extractfile(member) as source:
                    for block in iter(lambda:source.read(1024*1024),b''):h.update(block);size+=len(block)
            else:
                temporary=target.with_name(target.name+'.phase8-restore-tmp');target.parent.mkdir(parents=True,exist_ok=True)
                with temporary.open('xb') as output,tar.extractfile(member) as source:
                    for block in iter(lambda:source.read(1024*1024),b''):output.write(block);h.update(block);size+=len(block)
                if h.hexdigest()!=info['sha256'] or size!=info['bytes']:raise ValueError('Extracted bytes mismatch')
                if target.exists():raise FileExistsError('Target appeared during restore')
                temporary.rename(target);written+=1
            if h.hexdigest()!=info['sha256'] or size!=info['bytes']:raise ValueError('Archive content mismatch')
            if digest(target)!=info['sha256']:raise ValueError('Restored file mismatch')
    manifest_target=project/'reports/phase8_archive_manifest.json'
    if manifest_target.exists() and manifest_target.read_bytes()!=raw:raise FileExistsError('Different manifest receipt exists')
    manifest_target.parent.mkdir(parents=True,exist_ok=True)
    if not manifest_target.exists():manifest_target.write_bytes(raw)
    result={'passed':True,'archive_sha256':expected['archive_sha256'],'manifest_sha256':expected['manifest_sha256'],
        'verified_files':len(files),'written_files':written,'identical_existing_files':reused,
        'source_files_verified':len(manifest['source_sha256']),'restorer_sha256':digest(__file__)}
    receipt.parent.mkdir(parents=True,exist_ok=True)
    with receipt.open('x',encoding='utf-8') as output:json.dump(result,output,indent=2)
    print(json.dumps(result,indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--archive',required=True);parser.add_argument('--identity',required=True)
    parser.add_argument('--project',required=True);parser.add_argument('--receipt',required=True);a=parser.parse_args()
    restore(a.archive,a.identity,a.project,a.receipt)

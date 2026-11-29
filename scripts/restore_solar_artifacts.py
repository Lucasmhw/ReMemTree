"""Verify a complete Solar archive; optionally restore selected paths without replacement."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import tarfile


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024*1024), b''): h.update(block)
    return h.hexdigest()


def target_path(project, name):
    path = PurePosixPath(name)
    if not name or path.is_absolute() or '..' in path.parts or '\\' in name or ':' in name:
        raise ValueError('Unsafe archive path: '+name)
    if str(path) != name: raise ValueError('Noncanonical archive path: '+name)
    target = (project/name).resolve()
    if not target.is_relative_to(project) or target == project:
        raise ValueError('Archive path escapes project')
    return target


def restore(archive, identity, project, receipt, prefixes=(), extract_all=False, manifest_name='solar_archive_manifest.json'):
    archive, identity, project, receipt = map(lambda p: Path(p).resolve(), (archive, identity, project, receipt))
    if receipt.exists() or not receipt.is_relative_to(project):
        raise ValueError('Choose a fresh receipt inside the project')
    if extract_all and prefixes: raise ValueError('Choose all files or explicit prefixes')
    if Path(manifest_name).name != manifest_name or '/' in manifest_name or '\\' in manifest_name or ':' in manifest_name:
        raise ValueError('Manifest receipt must be a simple filename')
    manifest_target = target_path(project, 'reports/'+manifest_name)
    expected = json.loads(identity.read_text(encoding='utf-8'))
    if archive.stat().st_size != expected['archive_bytes'] or digest(archive) != expected['archive_sha256']:
        raise ValueError('Archive identity mismatch')
    for prefix in prefixes: target_path(project, prefix.rstrip('/'))
    selected = lambda name: extract_all or any(name == p.rstrip('/') or name.startswith(p.rstrip('/')+'/') for p in prefixes)
    with tarfile.open(archive, 'r:gz') as tar:
        members = tar.getmembers(); names = [m.name for m in members]
        if len(names) != len(set(names)) or any(not m.isfile() for m in members):
            raise ValueError('Only unique regular files are allowed')
        raw = tar.extractfile('ARTIFACT_MANIFEST.json').read()
        if hashlib.sha256(raw).hexdigest() != expected['manifest_sha256']:
            raise ValueError('Manifest identity mismatch')
        manifest = json.loads(raw); files = manifest['files']
        if set(names) != set(files)|{'ARTIFACT_MANIFEST.json'} or len(files) != expected['file_count']:
            raise ValueError('Archive membership differs')
        if sum(v['bytes'] for v in files.values()) != expected['uncompressed_bytes']:
            raise ValueError('Archive byte accounting differs')
        targets = {name: target_path(project, name) for name in files}
        if len(set(targets.values())) != len(targets): raise ValueError('Aliased paths')
        reserved = {archive, identity, receipt, manifest_target}
        if any(target in reserved for target in targets.values()): raise ValueError('Reserved path in archive')
        for name, value in manifest['source_sha256'].items():
            path = target_path(project, name)
            if not path.is_file() or digest(path) != value:
                raise ValueError('Use the matching source checkout: '+name)
        for prefix in prefixes:
            if not any(name == prefix.rstrip('/') or name.startswith(prefix.rstrip('/')+'/') for name in files):
                raise ValueError('Requested prefix is absent: '+prefix)
        chosen = {name: path for name, path in targets.items() if selected(name)}
        need_bytes = 0
        for name, path in chosen.items():
            if path.exists():
                if not path.is_file() or digest(path) != files[name]['sha256']:
                    raise FileExistsError('Different existing target preserved: '+str(path))
            else:
                if path.with_name(path.name+'.solar-restore-tmp').exists():
                    raise FileExistsError('Prior partial restoration preserved')
                need_bytes += files[name]['bytes']
        if need_bytes > shutil.disk_usage(project).free:
            raise OSError('Insufficient free space for the selected files')
        # Verify every member before writing any selected artifact.
        for member in members:
            if member.name == 'ARTIFACT_MANIFEST.json': continue
            h = hashlib.sha256(); size = 0
            with tar.extractfile(member) as handle:
                for block in iter(lambda: handle.read(1024*1024), b''): h.update(block); size += len(block)
            if size != files[member.name]['bytes'] or h.hexdigest() != files[member.name]['sha256']:
                raise ValueError('Archive content mismatch: '+member.name)
        written = 0; reused = 0
        for name, path in chosen.items():
            if path.exists(): reused += 1; continue
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_name(path.name+'.solar-restore-tmp')
            with tar.extractfile(name) as source, temporary.open('xb') as destination:
                shutil.copyfileobj(source, destination, length=1024*1024)
            if digest(temporary) != files[name]['sha256']: raise ValueError('Restoration changed bytes')
            if path.exists(): raise FileExistsError('Target appeared during restoration')
            temporary.rename(path); written += 1
        manifest_path = manifest_target
        if manifest_path.exists() and manifest_path.read_bytes() != raw:
            raise FileExistsError('Different manifest receipt preserved')
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        if not manifest_path.exists(): manifest_path.write_bytes(raw)
        result = dict(passed=True, archive_sha256=expected['archive_sha256'], manifest_sha256=expected['manifest_sha256'],
            verified_files=len(files), source_files_verified=len(manifest['source_sha256']),
            selected_files=len(chosen), written_files=written, identical_existing_files=reused,
            extract_all=extract_all, prefixes=list(prefixes), restorer_sha256=digest(__file__))
        receipt.parent.mkdir(parents=True, exist_ok=True)
        with receipt.open('x', encoding='utf-8') as handle: json.dump(result, handle, indent=2)
    print(json.dumps(result, indent=2)); return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--archive', required=True); p.add_argument('--identity', required=True)
    p.add_argument('--project', required=True); p.add_argument('--receipt', required=True)
    p.add_argument('--prefix', action='append', default=[]); p.add_argument('--extract-all', action='store_true')
    p.add_argument('--manifest-name', default='solar_archive_manifest.json')
    a = p.parse_args(); restore(a.archive, a.identity, a.project, a.receipt, a.prefix, a.extract_all, a.manifest_name)

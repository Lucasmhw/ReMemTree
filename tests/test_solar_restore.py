"""Check archive integrity before restoration and preserve existing user files."""
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tarfile
import pytest


def loader():
    path = Path(__file__).resolve().parents[1]/'scripts/restore_solar_artifacts.py'
    spec = importlib.util.spec_from_file_location('solar_restorer', path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def bundle(tmp_path, files, corrupt=False):
    project = tmp_path/'project'; project.mkdir()
    records = {name: dict(bytes=len(data), sha256=hashlib.sha256(data).hexdigest()) for name, data in files.items()}
    if corrupt: records[next(reversed(records))]['sha256'] = '0'*64
    raw = json.dumps(dict(files=records, source_sha256={})).encode()
    archive = tmp_path/'archive.tar.gz'
    with tarfile.open(archive, 'w:gz') as tar:
        for name, data in [*files.items(), ('ARTIFACT_MANIFEST.json', raw)]:
            member = tarfile.TarInfo(name); member.size = len(data); tar.addfile(member, io.BytesIO(data))
    identity = tmp_path/'identity.json'
    identity.write_text(json.dumps(dict(archive_bytes=archive.stat().st_size, archive_sha256=loader().digest(archive),
        manifest_sha256=hashlib.sha256(raw).hexdigest(), file_count=len(files), uncompressed_bytes=sum(map(len, files.values())))))
    return archive, identity, project


def test_verify_only_and_selective_restore(tmp_path):
    archive, identity, project = bundle(tmp_path, {'results/a': b'a', 'results/b': b'b'})
    module = loader()
    result = module.restore(archive, identity, project, project/'verify.json')
    assert result['verified_files'] == 2 and result['selected_files'] == 0
    assert not (project/'results').exists()
    result = module.restore(archive, identity, project, project/'restore.json', prefixes=['results/a'])
    assert result['written_files'] == 1 and (project/'results/a').read_bytes() == b'a'
    assert not (project/'results/b').exists()


def test_changed_target_is_preserved_before_any_writes(tmp_path):
    archive, identity, project = bundle(tmp_path, {'results/a': b'a', 'results/b': b'b'})
    (project/'results').mkdir(); (project/'results/b').write_bytes(b'user changes')
    with pytest.raises(FileExistsError): loader().restore(archive, identity, project, project/'receipt.json', extract_all=True)
    assert not (project/'results/a').exists()
    assert (project/'results/b').read_bytes() == b'user changes'


def test_corrupt_member_rejects_archive_before_any_writes(tmp_path):
    archive, identity, project = bundle(tmp_path, {'results/a': b'a', 'results/b': b'b'}, corrupt=True)
    with pytest.raises(ValueError, match='Archive content mismatch'):
        loader().restore(archive, identity, project, project/'receipt.json', extract_all=True)
    assert not (project/'results').exists()


@pytest.mark.parametrize('name', ['../escape', 'C:/escape'])
def test_unsafe_member_rejected_even_in_verify_only_mode(tmp_path, name):
    archive, identity, project = bundle(tmp_path, {name: b'bad'})
    with pytest.raises(ValueError, match='Unsafe archive path'):
        loader().restore(archive, identity, project, project/'receipt.json')

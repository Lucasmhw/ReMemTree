import hashlib,io,json,sys,tarfile
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from restore_context_artifacts import restore

def fixture(root,name='results/phase5/hello.txt',sources=None):
    content=b'original evidence';manifest={'files':{name:{'sha256':hashlib.sha256(content).hexdigest(),'bytes':len(content)}},'source_sha256':sources or {}}
    raw=json.dumps(manifest).encode();archive=root/'artifact.tar.gz'
    with tarfile.open(archive,'w:gz') as tar:
        for path,data in [(name,content),('ARTIFACT_MANIFEST.json',raw)]:
            info=tarfile.TarInfo(path);info.size=len(data);tar.addfile(info,io.BytesIO(data))
    identity=root/'identity.json';identity.write_text(json.dumps({'archive_sha256':hashlib.sha256(archive.read_bytes()).hexdigest(),
        'archive_bytes':archive.stat().st_size,'manifest_sha256':hashlib.sha256(raw).hexdigest(),'file_count':1}))
    return archive,identity

def test_restore_verifies_archive_and_preserves_identical_files(tmp_path):
    archive,identity=fixture(tmp_path);project=tmp_path/'project';project.mkdir()
    target=project/'results/phase5/hello.txt';target.parent.mkdir(parents=True);target.write_bytes(b'original evidence')
    restore(archive,identity,project,project/'reports/receipt.json')
    receipt=json.loads((project/'reports/receipt.json').read_text())
    assert receipt['passed'] and receipt['identical_existing_files']==1 and receipt['written_files']==0
    assert target.read_bytes()==b'original evidence'

def test_restore_refuses_different_existing_file_before_writing(tmp_path):
    archive,identity=fixture(tmp_path);project=tmp_path/'project';project.mkdir()
    target=project/'results/phase5/hello.txt';target.parent.mkdir(parents=True);target.write_bytes(b'user original')
    with pytest.raises(FileExistsError):restore(archive,identity,project,project/'reports/receipt.json')
    assert target.read_bytes()==b'user original';assert not (project/'reports').exists()

@pytest.mark.parametrize('name',['../escape.txt','/absolute.txt','C:/escape.txt','results\\escape.txt'])
def test_restore_rejects_unsafe_member_paths(tmp_path,name):
    archive,identity=fixture(tmp_path,name);project=tmp_path/'project';project.mkdir()
    with pytest.raises(ValueError):restore(archive,identity,project,project/'reports/receipt.json')
    assert list(project.iterdir())==[]

def test_restore_rejects_unsafe_source_paths(tmp_path):
    archive,identity=fixture(tmp_path,sources={'../secret':'unused'});project=tmp_path/'project';project.mkdir()
    with pytest.raises(ValueError,match='Unsafe'):restore(archive,identity,project,project/'reports/receipt.json')
    assert list(project.iterdir())==[]

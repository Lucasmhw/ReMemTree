"""Record code/configuration identity independently of run-machine Git metadata."""
import argparse
from pathlib import Path
from rememtree.utils import save_json,sha256,environment


def snapshot(output):
    root=Path(__file__).resolve().parents[1]
    files={}
    for directory in ('src','scripts','configs','tests'):
        for path in sorted((root/directory).rglob('*')):
            if path.is_file() and '__pycache__' not in path.parts and path.suffix in {'.py','.yaml','.yml'}:
                files[path.relative_to(root).as_posix()]=sha256(path)
    save_json(output,{'files_sha256':files,'environment':environment(),
        'purpose':'Match the final reviewable implementation; individual checkpoint hashes remain authoritative for weights',
        'note':'A source manifest is not an execution attestation or a cross-device bitwise guarantee'})
    print(f'Snapshotted {len(files)} source/config/test files to {output}')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',default='reports/source_manifest.json');a=p.parse_args();snapshot(a.output)

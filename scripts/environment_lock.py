"""Pin the installed dependency closure without machine-specific editable paths."""
import argparse
from importlib.metadata import distribution,PackageNotFoundError
from pathlib import Path
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

ROOTS=['numpy','torch','pandas','scipy','matplotlib','PyYAML','psutil','requests','einops',
       'pytest','reformer-pytorch']


def create(output):
    pending=list(ROOTS);versions={}
    while pending:
        name=canonicalize_name(pending.pop())
        if name in versions:continue
        try:dist=distribution(name)
        except PackageNotFoundError as error:raise RuntimeError(f'Missing required installed dependency: {name}') from error
        versions[name]=(dist.metadata['Name'],dist.version)
        for value in dist.requires or []:
            req=Requirement(value)
            if req.marker is None or req.marker.evaluate({'extra':''}):pending.append(req.name)
    text='# Exact observed dependency closure for THIS Python/platform.\n'
    text+='# Install the matching PyTorch wheel/index first; see README.\n'
    text+='\n'.join(f'{name}=={version}' for _,(name,version) in sorted(versions.items()))+'\n'
    Path(output).write_text(text,encoding='utf-8')
    print(f'Pinned {len(versions)} installed packages in {output}')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True);a=p.parse_args();create(a.output)

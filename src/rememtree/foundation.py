"""Pinned, unmodified official Chronos-2 zero-shot forecasting adapter.

Only public fixed-revision assets are fetched. Inference is local/offline.
Each forecast origin is its own multivariate attention group; origins never
share group attention. The reported point forecast is the official median,
which upstream also returns under the misleading name ``mean``.
"""
from __future__ import annotations
from datetime import datetime, timezone
import hashlib
import importlib
import io
import json
from pathlib import Path, PurePosixPath
import sys
import uuid
import zipfile

import numpy as np
import requests
import torch

from .utils import save_json, sha256

ROOT = Path(__file__).resolve().parents[2]
SOURCE_ROOT = ROOT/'third_party'/'chronos-forecasting'
MODEL_ROOT = ROOT/'third_party'/'chronos-2'
SOURCE_REPOSITORY = 'https://github.com/amazon-science/chronos-forecasting'
SOURCE_COMMIT = '1224fafa91e1ecd6674f5204066b159e40b5e4a1'
SOURCE_ARCHIVE_SHA256 = '058c749e94d6437121077d38a6e5b524f0a7f7f84ca4977a085c1fb80ab7fd11'
SOURCE_FILE_MAP_SHA256 = 'd64f96afa5b1e00ca61a6485efc1131701adcfe229afe38eb13f697b9d35f6d9'
SOURCE_ARCHIVE = f'https://codeload.github.com/amazon-science/chronos-forecasting/zip/{SOURCE_COMMIT}'
MODEL_ID = 'amazon/chronos-2'
MODEL_REVISION = '29ec3766d36d6f73f0696f85560a422f50e8498c'
WEIGHTS_SHA256 = 'ddcda3c7508bf2528087723e98a20707cc04b7f370ae275a9fd88078ddba4f42'
WEIGHTS_BYTES = 477930472
MODEL_BLOBS = {'config.json':'f3207394965100a2aa18820b87da3d2bbad3b1f0',
               'README.md':'f612bbc4b27e0a7bc8fca91d9ddfdc35aaf701bc'}
SOURCE_MANIFEST = '.rememtree-source.json'
MODEL_MANIFEST = '.rememtree-model.json'
PROTOCOLS = {
    'matched32': {
        'name':'Chronos2ZS_matched32','context_length':32,'input_scale':'bounded',
        'input_policy':'Train-only standardization, clip, divide sqrt(p); 32 historical positions with left zero padding; split resets.',
        'comparison_scope':'Same historical input values and window as the original lookback=32 supervised suite; zero-shot pretraining budget is not matched.',
    },
    'native_raw512': {
        'name':'Chronos2ZS_native_raw512','context_length':512,'input_scale':'raw',
        'input_policy':'Up to 512 already observed raw values in the current split, no external scaling/clipping or fabricated zero history; split resets.',
        'comparison_scope':'Different input context and preprocessing from the supervised suite. Separate stronger native zero-shot protocol, not a controlled architecture-only comparison.',
    },
}


def _get(url, **kwargs):
    response = requests.get(url, timeout=(20,180), headers={'User-Agent':'ReMemTree-research/0.1'}, **kwargs)
    response.raise_for_status()
    return response


def verify_source(root=SOURCE_ROOT):
    root=Path(root).resolve()
    manifest=json.loads((root/SOURCE_MANIFEST).read_text(encoding='utf-8'))
    if manifest.get('commit')!=SOURCE_COMMIT or manifest.get('repository')!=SOURCE_REPOSITORY:
        raise ValueError('Chronos source identity differs from the pinned official implementation')
    files=manifest['files_sha256']
    map_hash=hashlib.sha256(json.dumps(files,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    if manifest.get('archive_sha256')!=SOURCE_ARCHIVE_SHA256 or map_hash!=SOURCE_FILE_MAP_SHA256:
        raise ValueError('Chronos source manifest does not match the verified pinned archive')
    actual={path.relative_to(root).as_posix() for path in root.rglob('*')
            if path.is_file() and (path.suffix=='.py' or path.name in {'LICENSE','pyproject.toml'})}
    if set(files)!=actual:
        raise ValueError('Pinned Chronos source file set changed')
    for relative,digest in files.items():
        path=(root/relative).resolve()
        if not path.is_relative_to(root) or sha256(path)!=digest:
            raise ValueError(f'Pinned Chronos source changed: {relative}')
    return manifest


def verify_model(root=MODEL_ROOT):
    root=Path(root).resolve()
    manifest=json.loads((root/MODEL_MANIFEST).read_text(encoding='utf-8'))
    if (manifest.get('model_id'),manifest.get('revision'),manifest.get('weights_sha256'))!=(MODEL_ID,MODEL_REVISION,WEIGHTS_SHA256):
        raise ValueError('Chronos weights identity differs from the public pinned revision')
    expected={'config.json','README.md','model.safetensors'}
    if set(manifest['files_sha256'])!=expected:
        raise ValueError('Chronos model manifest is incomplete')
    for name,digest in manifest['files_sha256'].items():
        if sha256(root/name)!=digest:
            raise ValueError(f'Chronos model asset changed: {name}')
    for name,blob in MODEL_BLOBS.items():
        content=(root/name).read_bytes()
        if hashlib.sha1(f'blob {len(content)}\0'.encode()+content).hexdigest()!=blob:
            raise ValueError(f'Pinned official model metadata changed: {name}')
    if manifest['files_sha256']['model.safetensors']!=WEIGHTS_SHA256 or (root/'model.safetensors').stat().st_size!=WEIGHTS_BYTES:
        raise ValueError('Downloaded model is not the fixed official 119.5M-parameter checkpoint')
    return manifest


def fetch_foundation(source_root=SOURCE_ROOT, model_root=MODEL_ROOT):
    """Download source and 478MB public weights; never replace verified assets."""
    source_root,model_root=Path(source_root).resolve(),Path(model_root).resolve()
    if source_root.exists():
        source=verify_source(source_root)
    else:
        archive_content=_get(SOURCE_ARCHIVE).content
        if hashlib.sha256(archive_content).hexdigest()!=SOURCE_ARCHIVE_SHA256:
            raise ValueError('Official Chronos source archive differs from the verified snapshot')
        stage=source_root.with_name(source_root.name+'.download-'+uuid.uuid4().hex[:8])
        stage.mkdir(parents=True)
        files={}
        prefix=f'chronos-forecasting-{SOURCE_COMMIT}'
        with zipfile.ZipFile(io.BytesIO(archive_content)) as archive:
            for member in archive.infolist():
                parts=PurePosixPath(member.filename).parts
                if not parts or parts[0]!=prefix or '..' in parts:
                    raise ValueError('Unexpected Chronos source archive path')
                if member.is_dir() or len(parts)==1: continue
                if ((member.external_attr>>16)&0o170000)==0o120000:
                    raise ValueError('Unexpected source symlink')
                relative=Path(*parts[1:]);target=(stage/relative).resolve()
                if not target.is_relative_to(stage.resolve()): raise ValueError('Archive traversal')
                target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(archive.read(member))
                if target.suffix=='.py' or target.name in {'LICENSE','pyproject.toml'}:
                    files[relative.as_posix()]=sha256(target)
        source={'repository':SOURCE_REPOSITORY,'commit':SOURCE_COMMIT,'archive_url':SOURCE_ARCHIVE,
                'archive_sha256':hashlib.sha256(archive_content).hexdigest(),'files_sha256':files,
                'retrieved_utc':datetime.now(timezone.utc).isoformat()}
        save_json(stage/SOURCE_MANIFEST,source)
        stage.rename(source_root)
    if (model_root/MODEL_MANIFEST).exists():
        return {'source':source,'model':verify_model(model_root)}
    model_root.mkdir(parents=True,exist_ok=True)
    for name,blob in MODEL_BLOBS.items():
        path=model_root/name
        content=path.read_bytes() if path.exists() else _get(f'https://huggingface.co/{MODEL_ID}/resolve/{MODEL_REVISION}/{name}').content
        git_hash=hashlib.sha1(f'blob {len(content)}\0'.encode()+content).hexdigest()
        if git_hash!=blob: raise ValueError(f'Official model metadata blob mismatch: {name}')
        if not path.exists(): path.write_bytes(content)
    path=model_root/'model.safetensors'
    if not path.exists():
        partial=path.with_suffix('.safetensors.partial')
        # Keep interrupted downloads for inspection. A subsequent request starts
        # afresh, then verifies the complete public LFS SHA256 before promotion.
        response=_get(f'https://huggingface.co/{MODEL_ID}/resolve/{MODEL_REVISION}/model.safetensors?download=true',stream=True)
        downloaded=0;last_report=0
        with partial.open('wb') as handle:
            for chunk in response.iter_content(chunk_size=4*1024*1024):
                if not chunk: continue
                handle.write(chunk);downloaded+=len(chunk)
                if downloaded-last_report>=64*1024*1024:
                    print(f'Chronos-2 weights: {downloaded}/{WEIGHTS_BYTES} bytes',flush=True);last_report=downloaded
        if partial.stat().st_size!=WEIGHTS_BYTES or sha256(partial)!=WEIGHTS_SHA256:
            raise ValueError('Official Chronos-2 weights size/SHA256 mismatch; partial retained')
        partial.replace(path)
    if path.stat().st_size!=WEIGHTS_BYTES or sha256(path)!=WEIGHTS_SHA256:
        raise ValueError('Existing Chronos-2 weights have an unexpected hash')
    model={'model_id':MODEL_ID,'revision':MODEL_REVISION,'weights_sha256':WEIGHTS_SHA256,
           'weights_bytes':WEIGHTS_BYTES,'source_commit':SOURCE_COMMIT,
           'files_sha256':{name:sha256(model_root/name) for name in [*MODEL_BLOBS,'model.safetensors']},
           'retrieved_utc':datetime.now(timezone.utc).isoformat(),
           'license':'Apache-2.0; retain official source LICENSE and model card',
           'public_ungated':True,'model_url':f'https://huggingface.co/{MODEL_ID}/tree/{MODEL_REVISION}',
           'training_overlap_status':'Unresolved for individual evaluation series; model card lists real-world Chronos and GiftEvalPretrain data plus synthetic data. Do not assert contamination-free scores.'}
    save_json(model_root/MODEL_MANIFEST,model)
    return {'source':source,'model':verify_model(model_root)}


def load_pipeline(device='cpu', dtype='float32', source_root=SOURCE_ROOT, model_root=MODEL_ROOT,
                  dependency_root=None):
    """Import only fixed official source; load local safetensors without network."""
    source_root,model_root=Path(source_root).resolve(),Path(model_root).resolve()
    source,weights=verify_source(source_root),verify_model(model_root)
    if dependency_root is not None:
        sys.path.insert(0,str(Path(dependency_root).resolve()))
    module_root=source_root/'src'
    if 'chronos' in sys.modules:
        existing=Path(sys.modules['chronos'].__file__).resolve()
        if not existing.is_relative_to(module_root):
            raise RuntimeError('A different chronos implementation is already imported; use a fresh process')
    sys.path.insert(0,str(module_root))
    module=importlib.import_module('chronos')
    if not Path(module.__file__).resolve().is_relative_to(module_root):
        raise RuntimeError('Official pinned source import failed')
    dtypes={'float32':torch.float32,'bfloat16':torch.bfloat16}
    if dtype not in dtypes: raise ValueError('Use float32 or bfloat16')
    pipeline=module.Chronos2Pipeline.from_pretrained(str(model_root),device_map=device,
        torch_dtype=dtypes[dtype],local_files_only=True,trust_remote_code=False)
    pipeline.model.eval()
    for parameter in pipeline.model.parameters(): parameter.requires_grad_(False)
    return pipeline,{'source':source,'model':weights,'dtype':dtype,'device':str(device)}


def build_contexts(segment, origins, protocol='matched32'):
    """Construct [p, history] tasks using values at or before each origin only."""
    if protocol not in PROTOCOLS: raise ValueError(f'Unknown foundation protocol {protocol}')
    spec=PROTOCOLS[protocol];length=spec['context_length']
    values=segment.y if spec['input_scale']=='bounded' else segment.raw
    if protocol=='matched32' and segment.lookback!=32:
        raise ValueError('matched32 requires the shared lookback=32 task')
    contexts=[]
    for origin in origins:
        if not isinstance(origin,(int,np.integer)) or not 0<=origin<segment.n_origins:
            raise ValueError('Forecast origin lies outside the valid task')
        observed=values[max(0,int(origin)+1-length):int(origin)+1]
        if protocol=='matched32':
            context=np.zeros((values.shape[1],length),dtype=np.float32)
            context[:,-len(observed):]=observed.T
        else:
            context=np.asarray(observed.T,dtype=np.float32).copy()
        if not np.isfinite(context).all(): raise ValueError('Foundation context contains nonfinite observed values')
        contexts.append(context)
    return contexts


class Chronos2Adapter:
    def __init__(self,pipeline,protocol='matched32'):
        if protocol not in PROTOCOLS: raise ValueError(f'Unknown foundation protocol {protocol}')
        self.pipeline=pipeline;self.protocol=protocol
        self.quantile_levels=np.asarray(pipeline.quantiles,dtype=np.float64)
        indices=np.flatnonzero(np.isclose(self.quantile_levels,.5,rtol=0,atol=1e-12))
        if len(indices)!=1: raise ValueError('Pinned model must have one median quantile')
        self.median_index=int(indices[0])

    def predict(self,contexts,horizon):
        """Return median [B,p] and quantiles [B,p,Q] at t+horizon, in input units."""
        if not contexts or horizon<1: raise ValueError('Nonempty contexts and positive horizon required')
        p=contexts[0].shape[0]
        for context in contexts:
            if context.ndim!=2 or context.shape[0]!=p or p<1 or not 1<=context.shape[1]<=PROTOCOLS[self.protocol]['context_length'] or not np.isfinite(context).all():
                raise ValueError('Expected finite [variates, history] contexts')
            if self.protocol=='matched32' and context.shape[1]!=32:
                raise ValueError('matched32 must use exactly 32 padded historical positions')
        if horizon>self.pipeline.model_prediction_length:
            raise ValueError('Horizon exceeds the official native forecast length; no unrolling heuristic enabled')
        with torch.inference_mode():
            output=self.pipeline.predict(contexts,prediction_length=int(horizon),batch_size=p*len(contexts),
                context_length=PROTOCOLS[self.protocol]['context_length'],cross_learning=False,
                limit_prediction_length=True)
        if len(output)!=len(contexts): raise ValueError('Official pipeline output count differs from input tasks')
        quantiles=np.stack([item.detach().cpu().numpy()[:,:,-1] for item in output]).astype(np.float64)
        if quantiles.shape!=(len(contexts),p,len(self.quantile_levels)) or not np.isfinite(quantiles).all():
            raise FloatingPointError('Nonfinite or misshaped official Chronos forecast')
        return quantiles[:,:,self.median_index],quantiles


def to_model_scale(values,scaler,protocol):
    """Map outputs into evaluation units without clipping predicted values."""
    values=np.asarray(values,dtype=np.float64)
    if protocol=='matched32': return values
    if protocol!='native_raw512': raise ValueError('Unknown protocol')
    p=len(scaler.mean)
    shape=(1,p) if values.ndim==2 else (1,p,1)
    return (values-scaler.mean.reshape(shape))/scaler.std.reshape(shape)/np.sqrt(p)

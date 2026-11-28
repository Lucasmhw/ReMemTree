"""Explicit read-only artifact path translation across machines and OS families.

This module never rewrites stored metadata, searches for files, or weakens hash
checks. Mappings operate on path components, not string/basename guesses.
"""
from __future__ import annotations
from dataclasses import dataclass
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
from typing import Mapping


ENVIRONMENT_VARIABLE='REMEMTREE_ARTIFACT_PATH_MAP'


def _syntax(value):
    # A POSIX absolute path must remain POSIX when the auditor runs on Windows.
    # Windows drive paths and backslash UNC paths are recognized on either OS.
    if re.match(r'^[A-Za-z]:',value) or value.startswith('\\\\'): return 'windows'
    return 'posix' if value.startswith('/') else 'relative'


def _parts(value):
    syntax=_syntax(value)
    if syntax=='relative' and value.startswith('\\'):
        raise ValueError('Root-relative Windows paths have no recorded drive and cannot be mapped')
    path=(PureWindowsPath(value) if syntax=='windows' else
          PurePosixPath(value.replace('\\','/') if syntax=='relative' else value))
    if syntax=='windows' and path.drive and not path.is_absolute():
        raise ValueError('Drive-relative Windows paths are ambiguous; use an absolute recorded path')
    parts=path.parts
    compared=tuple(part.casefold() for part in parts) if syntax=='windows' else parts
    return syntax,parts,compared


def _unique_object(pairs):
    value={}
    for key,item in pairs:
        if key in value: raise ValueError(f'Duplicate artifact path-map key: {key}')
        value[key]=item
    return value


@dataclass(frozen=True)
class ResolvedArtifactPath:
    recorded: str
    path: Path
    mapping_applied: bool
    source_prefix: str | None = None
    destination_prefix: str | None = None

    def report(self):
        return {'recorded':self.recorded,'actual_path':str(self.path.absolute()),
                'mapping_applied':self.mapping_applied,'source_prefix':self.source_prefix,
                'destination_prefix':self.destination_prefix}


@dataclass(frozen=True)
class _Rule:
    source: str
    syntax: str
    parts: tuple[str,...]
    destination: Path


class ArtifactPathMap:
    def __init__(self,mapping: Mapping[str,str] | None = None):
        self.rules=[]
        canonical=set()
        if mapping is not None and not isinstance(mapping,Mapping):
            raise ValueError('Artifact path map must be a JSON object of old-prefix:new-absolute-prefix strings')
        for source,destination in (mapping or {}).items():
            if not isinstance(source,str) or not isinstance(destination,str) or not source or not destination:
                raise ValueError('Artifact path-map prefixes must be nonempty strings')
            if '\0' in source or '\0' in destination:
                raise ValueError('NUL is not allowed in an artifact path')
            syntax,parts,compared=_parts(source)
            if not parts or '..' in parts:
                raise ValueError('A mapping source must be an explicit non-parent path prefix; dot/empty roots are not allowed')
            key=(syntax,compared)
            if key in canonical:
                raise ValueError('Duplicate normalized artifact path-map prefix')
            canonical.add(key)
            target=Path(destination)
            if not target.is_absolute():
                raise ValueError('Mapping destination must be an absolute path on the auditing machine')
            self.rules.append(_Rule(source,syntax,compared,target.resolve()))
        self.rules.sort(key=lambda rule:len(rule.parts),reverse=True)

    @property
    def enabled(self):
        return bool(self.rules)

    @classmethod
    def from_json(cls,text):
        try:
            mapping=json.loads(text.lstrip('\ufeff'),object_pairs_hook=_unique_object)
        except (json.JSONDecodeError,AttributeError) as error:
            raise ValueError('Artifact path map is not valid JSON') from error
        if not isinstance(mapping,dict):
            raise ValueError('Artifact path map must be a JSON object')
        return cls(mapping)

    @classmethod
    def from_environment(cls):
        text=os.environ.get(ENVIRONMENT_VARIABLE)
        return cls() if text is None or text=='' else cls.from_json(text)

    def resolve(self,value):
        recorded=os.fspath(value)
        if not isinstance(recorded,str): raise ValueError('Artifact paths must be text paths')
        # Preserve Path(value) behavior exactly unless a rule actually applies.
        if not self.enabled:
            return ResolvedArtifactPath(recorded,Path(recorded),False)
        syntax,parts,compared=_parts(recorded)
        for rule in self.rules:
            if syntax!=rule.syntax or compared[:len(rule.parts)]!=rule.parts:
                continue
            suffix=parts[len(rule.parts):]
            if '..' in suffix:
                raise ValueError(f'Mapped artifact path contains parent traversal: {recorded}')
            # POSIX filenames containing a backslash cannot be translated to
            # Windows component semantics without guessing their meaning.
            if syntax=='posix' and os.name=='nt' and any('\\' in part or ':' in part for part in suffix):
                raise ValueError('POSIX path component cannot be represented unambiguously on Windows')
            actual=rule.destination.joinpath(*suffix).resolve()
            if not actual.is_relative_to(rule.destination):
                raise ValueError(f'Mapped artifact escaped the explicit destination prefix: {recorded}')
            return ResolvedArtifactPath(recorded,actual,True,rule.source,str(rule.destination))
        return ResolvedArtifactPath(recorded,Path(recorded),False)


def load_path_map(value=None):
    """None inherits the process environment; {} explicitly disables mapping."""
    if value is None: return ArtifactPathMap.from_environment()
    if isinstance(value,ArtifactPathMap): return value
    if isinstance(value,str): return ArtifactPathMap.from_json(value)
    return ArtifactPathMap(value)

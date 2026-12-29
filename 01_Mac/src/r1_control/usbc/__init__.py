"""Resolve A1 imports against a single pinned set of independent modules."""
from types import MappingProxyType
from .registry import read, validate, ROOT
VERSIONS = MappingProxyType(read())
COMPONENTS = validate(dict(VERSIONS))
__path__.extend(str(d) for d in COMPONENTS)

"""Typed assembly ports for the selected components."""
from .. import COMPONENTS
__path__.extend(str(d / "api") for d in COMPONENTS)

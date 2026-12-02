"""Compatibility alias for :mod:`kinematics.forward`.

Canonical implementation: kinematics/forward.py. Importing this legacy name
returns the same module object, preserving all symbols and monkeypatches.
"""
import sys as _sys
from kinematics import forward as _implementation

_sys.modules[__name__] = _implementation

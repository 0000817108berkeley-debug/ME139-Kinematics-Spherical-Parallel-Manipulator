"""Compatibility alias for :mod:`kinematics.inverse`.

Canonical implementation: kinematics/inverse.py. Importing this legacy name
returns the same module object, preserving all symbols and monkeypatches.
"""
import sys as _sys
from kinematics import inverse as _implementation

_sys.modules[__name__] = _implementation

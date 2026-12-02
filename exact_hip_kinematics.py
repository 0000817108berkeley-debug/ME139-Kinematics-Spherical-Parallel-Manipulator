"""Compatibility alias for :mod:`kinematics.cayley`.

Canonical implementation: kinematics/cayley.py. Importing this legacy name
returns the same module object, preserving all symbols and monkeypatches.
"""
import sys as _sys
from kinematics import cayley as _implementation

_sys.modules[__name__] = _implementation

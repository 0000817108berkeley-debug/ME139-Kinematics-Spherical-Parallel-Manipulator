"""Compatibility alias for :mod:`kinematics.transforms`.

Canonical implementation: kinematics/transforms.py. Importing this legacy name
returns the same module object, preserving all symbols and monkeypatches.
"""
import sys as _sys
from kinematics import transforms as _implementation

_sys.modules[__name__] = _implementation

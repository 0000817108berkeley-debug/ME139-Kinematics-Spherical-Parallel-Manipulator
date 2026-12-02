"""Compatibility alias for :mod:`kinematics.home`.

Canonical implementation: kinematics/home.py. Importing this legacy name
returns the same module object, preserving all symbols and monkeypatches.
"""
import sys as _sys
from kinematics import home as _implementation

_sys.modules[__name__] = _implementation

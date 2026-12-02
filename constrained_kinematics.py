"""Compatibility alias for :mod:`kinematics.closure`.

Canonical implementation: kinematics/closure.py. Importing this legacy name
returns the same module object, preserving all symbols and monkeypatches.
"""
import sys as _sys
from kinematics import closure as _implementation

if __name__ == "__main__":
    _implementation.main()
else:
    _sys.modules[__name__] = _implementation

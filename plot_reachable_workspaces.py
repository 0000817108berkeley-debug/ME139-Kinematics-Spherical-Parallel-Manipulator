"""Compatibility entry point for :mod:`plotting.workspaces.sphere_sweep`.

The implementation lives in the plotting package; existing imports and command
arguments are preserved. Use python -m plotting.workspaces.sphere_sweep for the canonical command.
"""
from plotting.workspaces.sphere_sweep import *  # noqa: F401,F403
from plotting.workspaces.sphere_sweep import main
import plotting.workspaces.sphere_sweep as _implementation


def __getattr__(name):
    return getattr(_implementation, name)


def __dir__():
    return sorted(set(globals()) | set(dir(_implementation)))


if __name__ == "__main__":
    main()

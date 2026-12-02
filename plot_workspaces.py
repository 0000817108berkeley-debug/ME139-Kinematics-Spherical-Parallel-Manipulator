"""Compatibility entry point for :mod:`plotting.workspaces.all_branches`.

The implementation lives in the plotting package; existing imports and command
arguments are preserved. Use python -m plotting.workspaces.all_branches for the canonical command.
"""
from plotting.workspaces.all_branches import *  # noqa: F401,F403
from plotting.workspaces.all_branches import main
import plotting.workspaces.all_branches as _implementation


def __getattr__(name):
    return getattr(_implementation, name)


def __dir__():
    return sorted(set(globals()) | set(dir(_implementation)))


if __name__ == "__main__":
    main()

"""Compatibility entry point for :mod:`plotting.workspaces.home_branch`.

The implementation lives in the plotting package; existing imports and command
arguments are preserved. Use python -m plotting.workspaces.home_branch for the canonical command.
"""
from plotting.workspaces.home_branch import *  # noqa: F401,F403
from plotting.workspaces.home_branch import main
import plotting.workspaces.home_branch as _implementation


def __getattr__(name):
    return getattr(_implementation, name)


def __dir__():
    return sorted(set(globals()) | set(dir(_implementation)))


if __name__ == "__main__":
    main()

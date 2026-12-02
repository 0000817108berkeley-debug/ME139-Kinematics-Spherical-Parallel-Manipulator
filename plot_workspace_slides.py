"""Compatibility entry point for :mod:`plotting.workspaces.slides`.

The implementation lives in the plotting package; existing imports and command
arguments are preserved. Use python -m plotting.workspaces.slides for the canonical command.
"""
from plotting.workspaces.slides import *  # noqa: F401,F403
from plotting.workspaces.slides import main
import plotting.workspaces.slides as _implementation


def __getattr__(name):
    return getattr(_implementation, name)


def __dir__():
    return sorted(set(globals()) | set(dir(_implementation)))


if __name__ == "__main__":
    main()

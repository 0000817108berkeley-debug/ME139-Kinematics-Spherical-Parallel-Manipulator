"""Compatibility entry point for :mod:`plotting.workspaces.solid_envelopes`.

The implementation lives in the plotting package; existing imports and command
arguments are preserved. Use python -m plotting.workspaces.solid_envelopes for the canonical command.
"""
from plotting.workspaces.solid_envelopes import *  # noqa: F401,F403
from plotting.workspaces.solid_envelopes import main
import plotting.workspaces.solid_envelopes as _implementation


def __getattr__(name):
    return getattr(_implementation, name)


def __dir__():
    return sorted(set(globals()) | set(dir(_implementation)))


if __name__ == "__main__":
    main()

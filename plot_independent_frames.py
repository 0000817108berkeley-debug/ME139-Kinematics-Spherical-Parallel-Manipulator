"""Compatibility entry point for :mod:`plotting.frames.independent`.

The implementation lives in the plotting package; existing imports and command
arguments are preserved. Use python -m plotting.frames.independent for the canonical command.
"""
from plotting.frames.independent import *  # noqa: F401,F403
from plotting.frames.independent import main
import plotting.frames.independent as _implementation


def __getattr__(name):
    return getattr(_implementation, name)


def __dir__():
    return sorted(set(globals()) | set(dir(_implementation)))


if __name__ == "__main__":
    main()

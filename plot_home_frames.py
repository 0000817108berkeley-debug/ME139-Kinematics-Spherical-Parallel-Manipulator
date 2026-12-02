"""Compatibility entry point for :mod:`plotting.frames.home`.

The implementation lives in the plotting package; existing imports and command
arguments are preserved. Use python -m plotting.frames.home for the canonical command.
"""
from plotting.frames.home import *  # noqa: F401,F403
from plotting.frames.home import main
import plotting.frames.home as _implementation


def __getattr__(name):
    return getattr(_implementation, name)


def __dir__():
    return sorted(set(globals()) | set(dir(_implementation)))


if __name__ == "__main__":
    main()

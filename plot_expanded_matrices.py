"""Compatibility entry point for :mod:`plotting.equations.expanded_matrices`."""
from plotting.equations.expanded_matrices import *  # noqa: F401,F403


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix-only", action="store_true",
                        help="Create separate PNGs containing only g(theta) = matrix; c/s notation unchanged")
    args = parser.parse_args()
    for path in save_expanded_matrices(matrix_only=args.matrix_only):
        print(f"Saved {path}")

"""Run python -m replication.build_native to enable the optional C++ backend."""
from .algorithms.solvers.native import build

if __name__ == '__main__':
    build()

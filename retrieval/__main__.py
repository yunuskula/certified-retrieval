import argparse
import unittest
from pathlib import Path

import torch as t

from .engine import Index, METHODS


def main():
    parser = argparse.ArgumentParser(prog="python -m retrieval")
    cmd = parser.add_subparsers(dest="command", required=True)
    cmd.add_parser("verify")
    cmd.add_parser("demo")
    cmd.add_parser("benchmark").add_argument("folder", type=Path)
    args = parser.parse_args()
    t.set_num_threads(1)
    t.set_num_interop_threads(1)
    t.use_deterministic_algorithms(True)
    if args.command == "verify":
        suite = unittest.defaultTestLoader.discover("tests")
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        raise SystemExit(not result.wasSuccessful())
    if args.command == "demo":
        idx = Index(t.tensor([[0], [1], [2]], dtype=t.short), block=1)
        for m in METHODS:
            print(m, idx.prepare(1, m)(t.tensor([[1]], dtype=t.short), 1))
    if args.command == "benchmark":
        from .bench import benchmark
        benchmark(args.folder)


if __name__ == "__main__":
    main()

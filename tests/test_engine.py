import itertools
import os
import json
import random
import unittest
from unittest.mock import patch

import torch as t

from retrieval import engine as e
from retrieval.data import FIXTURES, generate
from retrieval.reference import dot, oracle

S = t.int16


def run_case(x, q, k, block, scale):
    idx = e.Index(x, scale, block)
    gold = oracle(x.tolist(), q.tolist(), k)
    for method in ("certified", "exact"):
        result = idx.prepare(len(q), method)(q, k)
        if result.ranking != gold:
            raise AssertionError((method, result.ranking, gold))
    for row, code, residual in zip(x.tolist(), idx.codes.tolist(), idx.residual.tolist()):
        if residual != sum(abs(a - scale*b) for a, b in zip(row, code)):
            raise AssertionError("R")
        for query in q.tolist():
            score = dot(row, query)
            lo, hi = e.interval(t.tensor(dot(code, query)), max(map(abs, query)), residual, scale)
            if not lo <= score <= hi:
                raise AssertionError("interval")
    return gold


class Correctness(unittest.TestCase):
    def test_tiny(self):
        f = json.loads((FIXTURES / "tiny.json").read_bytes())
        x, q = (t.tensor(f[key], dtype=S) for key in ("documents", "queries"))
        for block in (1, 2, 4, 6, 7):
            gold = run_case(x, q, f["k"], block, 256)
            self.assertEqual(json.loads(json.dumps(gold)), f["expected"])

    def test_exhaustive(self):
        # Every length-two corpus over {-1,0,1}^2, including duplicates.
        domain = list(itertools.product(range(-1, 2), repeat=2))
        q = t.tensor(domain, dtype=S)
        for rows in itertools.product(domain, repeat=2):
            for k in (1, 2):
                run_case(t.tensor(rows, dtype=S), q, k, 1, 2)

    def test_differential(self):
        rng = random.Random(701)
        for _ in range(45):
            n, d = rng.randrange(1, 35), rng.choice([1, 3, 8, 31, 65])
            def matrix(rows):
                return t.tensor([rng.randrange(-32768, 32768) for _ in range(rows*d)],
                                dtype=S).view(rows, d)
            run_case(matrix(n), matrix(4), rng.choice([0, 1, n//2, n, n+10]),
                     rng.randint(1, 12), 1 << rng.randrange(13))

    def test_limits_and_cancellation(self):
        x = t.tensor([[-32768]*4096, [32767, -32768]*2048], dtype=S)
        with t.autocast("cpu", dtype=t.bfloat16):
            for scale in (1, 256, 4096):
                result = run_case(x, x, 2, 1, scale)
                self.assertEqual(result[0], [(0, 2**42), (1, 2**26)])
        with self.assertRaises(RuntimeError):
            e.mm(x.float(), x.double(), t.empty(2, 2, dtype=t.double))

    def test_encoding(self):
        x = t.tensor([[0., 0.], [1., 0.], [0., -1.], [3., 4.], [1e308, 0.]],
                     dtype=t.double)
        self.assertEqual(e.encode(x).tolist(),
                         [[0, 0], [32767, 0], [0, -32768], [19661, 26214], [32767, 0]])
        c, r = e.quantize(t.tensor([[-32768, 32767, -384, -128, 128, 384]], dtype=S), 256)
        self.assertEqual(c.tolist(), [[-128, 127, -2, 0, 0, 2]])
        self.assertEqual(r.item(), 255 + 4*128)

    def test_boundaries(self):
        for n in (0, 1, 7, 8, 9, 17):
            x, q = t.ones(n, 2, dtype=S), t.zeros(2, 2, dtype=S)
            for k in (0, 1, 8, n, n+5):
                gold = run_case(x, q, k, 8, 1)
                for m in e.METHODS:
                    self.assertEqual(e.Index(x, block=3).prepare(2, m)(q, k).ranking, gold)

    def test_invalid(self):
        x = t.ones(1, 2, dtype=S)
        for v in (float("nan"), float("inf"), -float("inf")):
            with self.assertRaises(ValueError):
                e.encode(t.tensor([[1., v]]))
        for bad in (x.long(), x[0], x[:, :0], x.expand(1, 2).repeat(1, 2049), x.to_sparse()):
            with self.assertRaises(ValueError):
                e.Index(bad)
        for scale in (0, -2, 3, True, 8192, 4.0):
            with self.assertRaises(ValueError):
                e.Index(x, scale)
        idx = e.Index(x)
        search = idx.prepare(1, "certified")
        for func, args in [(e.Index, (x, 1, 0)), (e.Index, (x, 1, 8193)),
                           (idx.prepare, (0, "exact")), (idx.prepare, (257, "certified")),
                           (idx.prepare, (1, "oops")), (search, (x, -1)), (search, (x, True)),
                           (search, (x.float(), 1)), (search, (x[:, :1], 1))]:
            with self.assertRaises(ValueError):
                func(*args)

    def test_provenance(self):
        f = generate(32, 16, 3)
        self.assertEqual(f.checkpoint, "c1f11ed40294b57154741e7ef9870ce115cce1e469b3873ab6a7516919d600b8")
        if os.getenv("RETRIEVAL_PORTABLE") == "1":
            from retrieval.data import digest
            self.assertEqual(digest(e.encode(f.docs), e.encode(f.queries)),
                             "9d6ade3925f73ff95e1019dea99023729b6f3a67da2b595fcfbee86baca2ac14")
            self.assertEqual(digest((f.docs*1e8).round().long(), (f.queries*1e8).round().long()),
                             "51d975f23bb3195ad71c3df8f844705ca4af07c85dec04154875b0c9bf8d4fed")
        else:
            self.assertEqual(f.fixture, "0c4e94d45c42ae5e18ca3469c1b20f1d18e9b416423677d83b7b74322d26d48a")

    def test_work_and_unsafe_screen(self):
        x, q = t.tensor([[0], [1], [2]], dtype=S), t.tensor([[1]], dtype=S)
        idx = e.Index(x, 256, 1)
        self.assertEqual(idx.prepare(1, "shortlist")(q, 1).ranking, [[(1, 1)]])
        safe = idx.prepare(1, "certified")(q, 1)
        self.assertEqual(safe.ranking, [[(2, 2)]])
        self.assertEqual(safe.evaluations, [1])
        self.assertEqual(idx.prepare(1, "certified")(q*0, 1).evaluations, [3])


class Mutations(unittest.TestCase):
    def witness(self, documents, query, patcher, expected_bad):
        x, q = t.tensor(documents, dtype=S), t.tensor([query], dtype=S)
        search = e.Index(x, 256, 1).prepare(1, "certified")
        target = oracle(documents, [query], 1)
        self.assertEqual(search(q, 1).ranking, target)
        with patcher:
            bad = search(q, 1).ranking
        self.assertEqual(bad, [[expected_bad]])
        self.assertNotEqual(bad, target)

    def test_signed_overflow(self):
        real = e.interval
        def narrow(a, peak, r, scale):
            return real(a, peak.short().abs().long(), r, scale)
        self.witness([[-1], [0]], [-32768], patch.object(e, "interval", narrow), (1, 0))

    def test_underestimated_radius(self):
        real = e.interval
        def underestimate(a, peak, r, scale):
            return real(a, peak, r // 2, scale)
        self.witness([[3], [2]], [1], patch.object(e, "interval", underestimate), (1, 2))

    def test_wrong_tie_prune(self):
        def strict(upper, start, kth):
            return upper > kth[0]
        self.witness([[256], [256]], [1], patch.object(e, "viable", strict), (1, 256))

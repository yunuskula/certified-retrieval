import unittest

import torch as t

from retrieval.engine import Index
from retrieval.reference import dot, oracle


class Selection(unittest.TestCase):
    def test_large_shortlist_spans_blocks(self):
        rng = t.Generator().manual_seed(907)
        for n in (7, 25, 31):
            x = t.randint(-200, 200, (n, 13), generator=rng, dtype=t.short)
            q = t.randint(-40, 40, (3, 13), generator=rng, dtype=t.short)
            idx = Index(x, 256, 4)
            search = idx.prepare(3, "shortlist")
            k = 6
            coarse = oracle(idx.codes.tolist(), q.tolist(), 2*k)
            expected = []
            for query, group in zip(q.tolist(), coarse):
                exact = [(i, dot(x[i].tolist(), query)) for i, _ in group]
                expected.append(sorted(exact, key=lambda pair: (-pair[1], pair[0]))[:k])
            self.assertEqual(search(q, k).ranking, expected)

    def test_snapshot_and_reuse(self):
        original = t.arange(30, dtype=t.short).view(3, 10).T
        x = original.clone()
        q = x[::3]
        idx = Index(original, 4, 3)
        original.zero_()
        search = idx.prepare(4, "certified")
        for k in (9, 1, 10, 0, 2):
            self.assertEqual(search(q, k).ranking, oracle(x.tolist(), q.tolist(), k))

    def test_quantization_all_coordinates(self):
        from retrieval.engine import quantize
        values = t.arange(-32768, 32768, dtype=t.int32).short().view(64, -1)
        for power in range(13):
            scale = 1 << power
            codes, _ = quantize(values, scale)
            # Independent signed divmod with ties to the even neighbor.
            expected = []
            for x in range(-32768, 32768):
                whole, rem = divmod(x, scale)
                if rem*2 > scale or (rem*2 == scale and whole % 2):
                    whole += 1
                expected.append(max(-128, min(whole, 127)))
            self.assertEqual(codes.flatten().tolist(), expected)

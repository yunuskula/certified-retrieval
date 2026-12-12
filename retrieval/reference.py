"""Slow integer oracle and independent exhaustive benchmark checks."""
import torch as t


def dot(x, q):
    return sum(int(a) * int(b) for a, b in zip(x, q, strict=True))


def oracle(corpus, queries, k):
    return [sorted(((i, dot(row, q)) for i, row in enumerate(corpus)),
                   key=lambda pair: (-pair[1], pair[0]))[:k] for q in queries]


def audit(index, queries, k):
    """Direct int64 products, no matmul, quantizer, heap or block selection."""
    from .engine import interval, mm

    rows = []
    checked = 0
    for q in queries:
        scores = []
        for start in range(0, len(index.x), index.block):
            part = slice(start, start + index.block)
            x = index.x[part]
            truth = (x.long() * q.long()).sum(1)
            c = index.codes[part]
            coarse = mm(c.double(), q[None].double(), t.empty(1, len(x), dtype=t.double))[0]
            lower, upper = interval(coarse, q.long().abs().max(), index.residual[part], index.scale)
            if not ((lower <= truth) & (truth <= upper)).all():
                raise ArithmeticError("certificate excluded a true score")
            checked += len(x)
            scores.extend(truth.tolist())
        ids = sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:k]
        rows.append([(i, scores[i]) for i in ids])
    return rows, checked

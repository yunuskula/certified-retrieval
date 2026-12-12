"""Row IDs are immutable positions in the private corpus snapshot."""
import heapq
from dataclasses import dataclass
from time import perf_counter_ns

import torch as t

MAX_D = 4096
MAX_BLOCK = 8192
MAX_BATCH = 256
METHODS = ("exact", "certified", "shortlist")


def check_matrix(x, types):
    if (type(x) is not t.Tensor or x.device.type != "cpu" or x.layout != t.strided
            or x.ndim != 2 or x.dtype not in types or not 1 <= x.size(1) <= MAX_D):
        raise ValueError("expected dense CPU matrix, supported dtype and width 1..4096")


def normalize(x):
    check_matrix(x, (t.float32, t.float64))
    if not t.isfinite(x).all():
        raise ValueError("nonfinite embedding")
    # Scale first to avoid overflow on finite values near the dtype limit.
    y = x.detach().double()
    peak = y.abs().amax(1, keepdim=True)
    y = y / t.where(peak == 0, 1., peak)
    norm = t.linalg.vector_norm(y, dim=1, keepdim=True)
    return y / t.where(norm == 0, 1., norm)


def encode(x):
    return (normalize(x) * 32768).round().clamp(-32768, 32767).short()


def quantize(x, scale):
    check_matrix(x, (t.int16,))
    if type(scale) is not int or not 1 <= scale <= 4096 or scale & (scale - 1):
        raise ValueError("scale must be a power of two in [1,4096]")
    codes = (x.double() / scale).round().clamp(-128, 127).to(t.int8)
    residual = (x.long() - scale * codes.long()).abs().sum(1)
    return codes, residual


def mm(rows, queries, out):
    # Reject an unexpected dispatch instead of silently accepting a lossy result.
    for a in (rows, queries, out):
        check_matrix_backend(a)
    with t.autocast("cpu", enabled=False):
        result = t.mm(queries, rows.T, out=out)
    check_matrix_backend(result)
    return result


def check_matrix_backend(a):
    if (type(a) is not t.Tensor or a.device.type != "cpu" or a.dtype != t.float64
            or a.layout != t.strided or a.is_mkldnn):
        raise RuntimeError("requires strided CPU binary64")


def interval(coarse, peak, residual, scale):
    center = coarse.long() * scale
    radius = peak * residual
    return center - radius, center + radius


def viable(upper, start, kth):
    score, neg_id = kth
    # Blocks never interleave. If start beats kth's ID, every ID here does.
    return upper >= score if start < -neg_id else upper > score


def offer(heap, limit, score, doc):
    key = (score, -doc)
    if len(heap) < limit:
        heapq.heappush(heap, key)
    elif key > heap[0]:
        heapq.heapreplace(heap, key)


def collect(heap, limit, scores, start=0, ids=None):
    # Stable sort preserves increasing row IDs within the block.
    order = t.argsort(scores, descending=True, stable=True)[:limit]
    values = scores[order].long().tolist()
    docs = (order + start if ids is None else ids[order]).tolist()
    for value, doc in zip(values, docs):
        offer(heap, limit, value, doc)


@dataclass
class Result:
    ranking: list  # batch of ordered (doc_id, integer score) pairs
    evaluations: list
    certificate_ns: int = 0


class Index:
    def __init__(self, corpus, scale=256, block=512):
        check_matrix(corpus, (t.int16,))
        if type(block) is not int or not 1 <= block <= MAX_BLOCK:
            raise ValueError("unsupported block")
        self.block, self.scale = block, scale
        self.x = corpus.contiguous().clone()
        self.codes, self.residual = quantize(self.x, scale)

    def prepare(self, batch, method):
        return Search(self, batch, method)


class Search:
    """One non-reentrant reusable workspace per method and batch size."""
    def __init__(self, index, batch, method):
        if method not in METHODS or type(batch) is not int or not 1 <= batch <= MAX_BATCH:
            raise ValueError("invalid method or batch size")
        self.index, self.batch, self.method = index, batch, method
        b, d = index.block, index.x.size(1)
        self.rows = t.empty((b, d), dtype=t.float64, device="cpu")
        self.scores = t.empty((batch, b), dtype=t.float64, device="cpu")
        self.rescore = t.empty((1, b), dtype=t.float64, device="cpu")

    @property
    def scratch_bytes(self):
        return self.rows.nbytes + self.scores.nbytes + self.rescore.nbytes

    def rerank(self, query, ids, heap, k):
        for chunk in ids.split(self.index.block):
            count = chunk.numel()
            if count:
                rows = self.rows[:count].copy_(self.index.x.index_select(0, chunk))
                exact = mm(rows, query, self.rescore[:, :count])
                collect(heap, k, exact[0], ids=chunk)

    @t.no_grad()
    def __call__(self, queries, k, *, profile=False):
        check_matrix(queries, (t.int16,))
        idx = self.index
        n, d = idx.x.shape
        if queries.shape != (self.batch, d) or type(k) is not int or k < 0:
            raise ValueError("query shape or k")
        k = min(k, n)
        heaps = [[] for _ in range(self.batch)]
        counts = [0] * self.batch
        elapsed = 0
        if not k:
            return Result(heaps, counts)
        q = queries.double().contiguous()
        peaks = queries.long().abs().amax(1)
        width = min(n, 2 * k)
        source = idx.x if self.method == "exact" else idx.codes
        for start in reversed(range(0, n, idx.block)):
            part = source[start:start + idx.block]
            m = len(part)
            scores = mm(self.rows[:m].copy_(part), q, self.scores[:, :m])
            for i, heap in enumerate(heaps):
                if self.method == "exact":
                    collect(heap, k, scores[i], start)
                    counts[i] += m
                elif self.method == "shortlist":
                    collect(heap, width, scores[i], start)
                else:
                    if profile:
                        begin = perf_counter_ns()
                    _, upper = interval(scores[i], peaks[i], idx.residual[start:start + m], idx.scale)
                    if len(heap) < k:
                        ids = t.arange(start, start + m, device="cpu")
                    else:
                        ids = t.nonzero(viable(upper, start, heap[0])).flatten() + start
                    if profile:
                        elapsed += perf_counter_ns() - begin
                    counts[i] += len(ids)
                    if len(ids):
                        self.rerank(q[i:i + 1], ids, heap, k)
        if self.method == "shortlist":
            for i, heap in enumerate(heaps):
                ids = t.tensor(sorted(-key[1] for key in heap), device="cpu")
                heap.clear()
                self.rerank(q[i:i + 1], ids, heap, k)
                counts[i] = len(ids)
        return Result([[(-neg, score) for score, neg in sorted(h, reverse=True)]
                       for h in heaps], counts, elapsed)

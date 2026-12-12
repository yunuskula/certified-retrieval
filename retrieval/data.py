"""topics-v1. No training, downloads or latent data-dependent parameters."""
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import torch as t

from .engine import normalize

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
VERSION = "topics-v1"
SEED = 28119
GROUPS = ("near", "cluster", "shift", "cluster") * 4


def digest(*tensors):
    h = hashlib.sha256()
    for x in tensors:
        h.update(str((x.dtype, tuple(x.shape))).encode())
        h.update(x.contiguous().numpy().tobytes())
    return h.hexdigest()


class Encoder(t.nn.Module):
    """Frozen 16-channel linear projection and tanh, shared across tiles."""
    def __init__(self):
        super().__init__()
        checkpoint = (FIXTURES / "encoder.json").read_bytes()
        self.sha = hashlib.sha256(checkpoint).hexdigest()
        weights = t.tensor(json.loads(checkpoint), dtype=t.float64) / 32
        self.register_buffer("weights", weights)

    def forward(self, x):
        z = t.nn.functional.linear(x.reshape(-1, 16), self.weights)
        return normalize(z.tanh().reshape_as(x))


@dataclass
class Dataset:
    docs: t.Tensor
    queries: t.Tensor
    labels: t.Tensor
    targets: t.Tensor
    checkpoint: str
    fixture: str


@t.no_grad()
def generate(n, d, separation, seed=SEED):
    if d % 16 or n < 32:
        raise ValueError("topic fixtures require tiled width and at least 32 documents")
    rng = t.Generator().manual_seed(seed)

    def noise(rows):
        return t.randn(rows, d, generator=rng, dtype=t.float64)

    topics = noise(16)
    labels = t.arange(n) % 16
    targets = t.arange(len(GROUPS))
    base = topics * separation
    docs = base[labels] + noise(n)
    queries = base[targets] + noise(len(targets))
    for i, group in enumerate(GROUPS):
        if group == "shift":
            queries[i] += 7 * noise(1)[0] + 3
        if group == "near":
            # Independent, tiny perturbations of the same latent example.
            anchor = base[i] + noise(1)[0]
            docs[i] = anchor + 0.0002 * noise(1)[0]
            docs[i + 16] = anchor + 0.0001 * noise(1)[0]
            queries[i] = anchor + 0.0001 * noise(1)[0]
    model = Encoder().eval()
    x, q = model(docs), model(queries)
    return Dataset(x, q, labels, targets, model.sha, digest(x, q, labels, targets))

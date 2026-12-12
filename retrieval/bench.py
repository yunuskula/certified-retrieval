"""Bounded, paired CPU experiments. One fresh interpreter per repetition/thread setting."""
import hashlib
import importlib.metadata
import json
import os
import platform
import random
import subprocess
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter_ns as clock

import psutil
import torch as t

from .data import GROUPS, SEED, VERSION, digest, generate
from .engine import METHODS, Index, encode
from .reference import audit, dot, oracle

BASE = dict(n=4096, d=64, k=5, batch=4, threads=1, separation=3, scale=256, block=512)
CASES = {
    "base": BASE,
    "more-docs": dict(BASE, n=8192),
    "wider": dict(BASE, d=128),
    "larger-k": dict(BASE, k=32),
    "single": dict(BASE, batch=1),
    "two-threads": dict(BASE, threads=2),
    "mixed": dict(BASE, separation=0.25),
    "coarse": dict(BASE, scale=1024),
    "saturated": dict(BASE, scale=1),
}
REPS = 3
PASSES = 3
WARMUPS = 2
ROOT = Path(__file__).resolve().parents[1]


def environment():
    if sys.platform == "win32":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    else:
        cpu = platform.processor()
    lock = (ROOT / "requirements.lock").read_bytes()
    versions = {}
    for line in lock.decode().splitlines():
        if "==" in line:
            name, wanted = line.split()[0].split("==")
            versions[name] = importlib.metadata.version(name)
            if versions[name] != wanted:
                raise RuntimeError("dependency mismatch: " + name)
    if platform.python_version() != (ROOT / ".python-version").read_text().strip():
        raise RuntimeError("wrong Python")
    return dict(cpu=cpu, logical=psutil.cpu_count(), physical=psutil.cpu_count(logical=False),
                ram_bytes=psutil.virtual_memory().total, platform=platform.platform(),
                python=sys.version, packages=versions, lock_sha256=hashlib.sha256(lock).hexdigest(),
                backend=t.__config__.parallel_info().splitlines(),
                capability=t.backends.cpu.get_cpu_capability(), intra=t.get_num_threads(),
                inter=t.get_num_interop_threads(), precision=t.get_float32_matmul_precision(),
                deterministic=t.are_deterministic_algorithms_enabled())


def preflight():
    tiny = json.loads((ROOT / "fixtures/tiny.json").read_bytes())
    x, q, k = tiny["documents"], tiny["queries"], tiny["k"]
    idx = Index(t.tensor(x, dtype=t.short), block=2)
    queries = t.tensor(q, dtype=t.short)
    for method in METHODS:
        if idx.prepare(len(q), method)(queries, k).ranking != oracle(x, q, k):
            raise ArithmeticError("preflight")
    f = generate(32, 16, 3)
    if f.fixture != "0c4e94d45c42ae5e18ca3469c1b20f1d18e9b416423677d83b7b74322d26d48a":
        raise ArithmeticError("fixture drift")
    return dict(tiny_sha256=hashlib.sha256((ROOT / "fixtures/tiny.json").read_bytes()).hexdigest(),
                seed=SEED, fixture=f.fixture, encoder=f.checkpoint)


def timed(func, *args):
    start = clock()
    value = func(*args)
    return value, clock() - start


def float_top(f, dtype, k):
    scores = f.queries.to(dtype) @ f.docs.to(dtype).T
    order = scores.argsort(descending=True, stable=True)[:, :k]
    return order.tolist(), scores


def check_output(result, method, gold, start, x, q):
    for j, pairs in enumerate(result.ranking, start):
        if method != "shortlist":
            if pairs != gold[j]:
                raise ArithmeticError(f"{method} ranking/score mismatch on query {j}")
        else:
            query = q[j].tolist()
            if any(dot(x[i].tolist(), query) != value for i, value in pairs):
                raise ArithmeticError("incorrect shortlist score")


def experiment(p, seed, passes=PASSES):
    rng = random.Random(seed)
    b, k = p["batch"], p["k"]
    if t.get_num_threads() != p["threads"] or len(GROUPS) % b:
        raise RuntimeError("thread or batch mismatch")
    f, generation = timed(generate, p["n"], p["d"], p["separation"])
    x, encoding = timed(encode, f.docs)
    q, query_encoding = timed(encode, f.queries)
    idx, building = timed(Index, x, p["scale"], p["block"])
    allocation, work = {}, {}
    methods = list(METHODS)
    rng.shuffle(methods)
    for method in methods:
        work[method], allocation[method] = timed(idx.prepare, b, method)
    gold, checked = audit(idx, q, k)
    expected_short = []
    for query in q:
        coarse = (idx.codes.long() * query.long()).sum(1).tolist()
        ids = sorted(range(len(x)), key=lambda j: (-coarse[j], j))[:2*k]
        pairs = [(j, dot(x[j].tolist(), query.tolist())) for j in ids]
        expected_short.append(sorted(pairs, key=lambda a: (-a[1], a[0]))[:k])
    f64, s64 = float_top(f, t.double, k)
    f32, s32 = float_top(f, t.float32, k)
    max_error = (s32.double() - s64).abs().amax(1).tolist()
    del s32, s64
    batches = list(range(0, len(q), b))
    for warmup in range(WARMUPS):
        rng.shuffle(methods)
        start = batches[warmup % len(batches)]
        for method in methods:
            out = work[method](q[start:start+b], k)
            check_output(out, method, gold, start, x, q)
    samples = []
    rankings = {m: [None]*len(q) for m in methods}
    counts = {m: [None]*len(q) for m in methods}
    for iteration in range(passes):
        rng.shuffle(batches)
        for start in batches:
            rng.shuffle(methods)
            query = q[start:start+b]
            times = {}
            results = {}
            for method in methods:
                results[method], times[method] = timed(work[method], query, k)
            for method, out in results.items():
                check_output(out, method, gold, start, x, q)
                if iteration and (out.ranking != rankings[method][start:start+b]
                                  or out.evaluations != counts[method][start:start+b]):
                    raise ArithmeticError("nondeterministic output")
                rankings[method][start:start+b] = out.ranking
                counts[method][start:start+b] = out.evaluations
            samples.append(dict(iteration=iteration, start=start, order=methods.copy(), ns=times))
    if rankings["shortlist"] != expected_short:
        raise ArithmeticError("fixed shortlist disagrees with independent screen")
    diagnostic = []
    for start in sorted(batches):
        out = work["certified"](q[start:start+b], k, profile=True)
        check_output(out, "certified", gold, start, x, q)
        diagnostic.append(out.certificate_ns)
    mem = psutil.Process().memory_info()
    return dict(dataset=VERSION, seed=SEED, shuffle_seed=seed, encoder_sha256=f.checkpoint,
                float_sha256=f.fixture, canonical_sha256=digest(x, q), groups=GROUPS,
                certificates=checked, gold=gold, rankings=rankings, evaluations=counts,
                float64=f64, float32=f32, max_abs_error=max_error, targets=f.targets.tolist(),
                label_modulus=16, samples=samples, diagnostic_ns=diagnostic,
                generation_ns=generation, encode_ns=encoding, query_encode_ns=query_encoding,
                build_ns=building, allocation_ns=allocation, warmups=WARMUPS, passes=passes,
                bytes=dict(canonical=idx.x.nbytes, codes=idx.codes.nbytes, residual=idx.residual.nbytes,
                           float_docs=f.docs.nbytes, scratch=work["exact"].scratch_bytes,
                           rss=mem.rss, peak_rss=mem.peak_wset))


def worker(folder, rep, threads, revision):
    t.set_num_threads(threads)
    t.set_num_interop_threads(1)
    t.set_float32_matmul_precision("highest")
    t.use_deterministic_algorithms(True)
    seed = 10007 * (rep + 1) + threads
    names = [name for name, p in CASES.items() if p["threads"] == threads]
    random.Random(seed).shuffle(names)
    path = folder / f"rep{rep}-t{threads}.jsonl"
    with path.open("x", encoding="utf8", newline="\n") as file:
        def save(row):
            file.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
            file.flush()
            os.fsync(file.fileno())

        try:
            env = environment()
            check = preflight()
            save(dict(status="ready", revision=revision, rep=rep, env=env, preflight=check,
                      utc=datetime.now(timezone.utc).isoformat(),
                      case_order=names, order_seed=seed, units="ns, bytes", schema=1))
            for i, name in enumerate(names):
                p = CASES[name]
                result = experiment(p, seed*100+i)
                save(dict(status="ok", case=name, params=p, **result))
                print(rep, name, "ok", flush=True)
            save(dict(status="complete", failed=[], skipped=[]))
        except Exception as exc:
            # Keep traceback locations relative to the project, never machine paths.
            frames = traceback.extract_tb(exc.__traceback__)
            save(dict(status="failed", error=type(exc).__name__,
                      locations=[[Path(f.filename).name, f.lineno] for f in frames]))
            raise


def benchmark(folder):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()
    if git("status", "--porcelain"):
        raise RuntimeError("commit inputs first; write trials under ignored runs/ or outside Git")
    revision = git("rev-parse", "HEAD")
    folder.mkdir(parents=True, exist_ok=False)
    jobs = [(rep, threads) for rep in range(REPS) for threads in (1, 2)]
    random.Random(SEED).shuffle(jobs)
    (folder / "plan.json").write_bytes((json.dumps(dict(jobs=jobs, seed=SEED, cases=CASES,
        passes=PASSES, warmups=WARMUPS, revision=revision), indent=2) + "\n").encode())
    for rep, threads in jobs:
        env = dict(os.environ, OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads),
                   OPENBLAS_NUM_THREADS="1", PYTHONHASHSEED="0")
        subprocess.run([sys.executable, "-m", "retrieval.bench", str(folder), str(rep),
                        str(threads), revision], check=True, env=env)


if __name__ == "__main__":
    worker(Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])

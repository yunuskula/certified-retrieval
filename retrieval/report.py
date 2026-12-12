"""Rebuild the published tables from JSONL, optionally replaying numerical evidence."""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from statistics import mean, median

from .bench import CASES, GROUPS, METHODS, PASSES, REPS, ROOT, SEED, VERSION, WARMUPS


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def validate(r):
    p = r["params"]
    b, n, k = p["batch"], p["n"], p["k"]
    size = len(GROUPS)
    require(r["status"] == "ok" and r["groups"] == list(GROUPS) and
            r["seed"] == SEED and r["dataset"] == VERSION and
            r["passes"] == PASSES and r["warmups"] == WARMUPS, "trial settings")
    require(r["certificates"] == n*size, "coverage")
    expected = [(i, j) for i in range(PASSES) for j in range(0, size, b)]
    require(sorted((a["iteration"], a["start"]) for a in r["samples"]) == expected,
            "missing or duplicate batches")
    for a in r["samples"]:
        require(sorted(a["order"]) == sorted(METHODS) == sorted(a["ns"]) and
                all(x > 0 for x in a["ns"].values()), "timing pair")
    for m in METHODS:
        pairs = r["rankings"][m]
        require(len(pairs) == size == len(r["evaluations"][m]), "missing query")
        for row in pairs:
            require(len(row) == k == len(set(ids(row))) and
                    all(0 <= i < n for i in ids(row)) and
                    sorted(row, key=lambda x: (-x[1], x[0])) == row, "order")
        if m != "shortlist":
            require(pairs == r["gold"], "incorrect exact ranking or score")
        for count in r["evaluations"][m]:
            require(k <= count <= n, "evaluations")
            if m != "certified":
                require(count == (n if m == "exact" else min(n, 2*k)), "work")
    require(len(r["diagnostic_ns"]) == size//b, "diagnostics")


def ids(row):
    return [i for i, _ in row]


def matches(x, y):
    return sum(a == b for a, b in zip(x, y, strict=True))


def recall(x, y):
    return mean(len(set(a) & set(b))/len(a) for a, b in zip(x, y, strict=True))


def precision(r, rankings, group=None):
    return mean((i % r["label_modulus"]) == target
                for row, target, g in zip(rankings, r["targets"], r["groups"], strict=True)
                if group is None or g == group for i in row)


def load(folder):
    plan = json.loads((folder / "plan.json").read_bytes())
    require(plan["cases"] == CASES and plan["seed"] == SEED and plan["passes"] == PASSES
            and plan["warmups"] == WARMUPS, "plan mismatch")
    require(sorted(plan["jobs"]) == [[i,j] for i in range(REPS) for j in (1, 2)], "jobs")
    records = {name: [] for name in CASES}
    expected = {f"rep{i}-t{j}.jsonl" for i, j in plan["jobs"]}
    require({x.name for x in folder.glob("*.jsonl")} == expected, "worker files")
    for rep, threads in plan["jobs"]:
        path = folder / f"rep{rep}-t{threads}.jsonl"
        head, *rows, end = map(json.loads, path.read_bytes().splitlines())
        require(head["status"] == "ready" and head["revision"] == plan["revision"]
                and head["rep"] == rep and head["env"]["intra"] == threads
                and head["env"]["inter"] == 1 and head["env"]["deterministic"]
                and head["env"]["precision"] == "highest", "worker configuration")
        for key, file in [("encoder", "fixtures/encoder.json"), ("tiny_sha256", "fixtures/tiny.json"),
                          ("lock_sha256", "requirements.lock")]:
            source = head["env"] if key == "lock_sha256" else head["preflight"]
            require(hashlib.sha256((ROOT / file).read_bytes()).hexdigest() == source[key], file)
        require(end == dict(status="complete", failed=[], skipped=[]), "unfinished trial")
        names = [name for name, p in CASES.items() if p["threads"] == threads]
        require([r["case"] for r in rows] == head["case_order"] and
                sorted(head["case_order"]) == sorted(names), "trial order")
        for r in rows:
            name = r["case"]
            require(r["params"] == CASES[name] and
                    r["encoder_sha256"] == head["preflight"]["encoder"], name)
            validate(r)
            records[name].append(r)
    for name, rows in records.items():
        require(len(rows) == REPS, "incomplete repetitions")
        for key in ("canonical_sha256", "float_sha256", "gold", "rankings", "evaluations",
                    "float32", "float64", "max_abs_error", "targets", "label_modulus"):
            require(all(r[key] == rows[0][key] for r in rows), name + " drift: " + key)
    return records, plan


def replay(r, portable=False):
    import torch as t
    from .data import digest, generate
    from .engine import Index, encode
    from .reference import audit

    p = r["params"]
    t.set_num_threads(p["threads"])
    t.use_deterministic_algorithms(True)
    f = generate(p["n"], p["d"], p["separation"], r["seed"])
    x, q = encode(f.docs), encode(f.queries)
    if not portable:
        require(f.fixture == r["float_sha256"], "binary64 fixture drift")
    require(digest(x, q) == r["canonical_sha256"]
            and f.targets.tolist() == r["targets"]
            and (t.arange(len(x)) % r["label_modulus"]).equal(f.labels), "fixture drift")
    idx = Index(x, p["scale"], p["block"])
    k, b = p["k"], p["batch"]
    truth, checks = audit(idx, q, k)
    require([list(map(list, row)) for row in truth] == r["gold"] and
            checks == r["certificates"], "reference drift")
    for m in METHODS:
        search = idx.prepare(b, m)
        for i in range(0, len(q), b):
            out = search(q[i:i+b], k)
            require([list(map(list, row)) for row in out.ranking] == r["rankings"][m][i:i+b]
                    and out.evaluations == r["evaluations"][m][i:i+b], "replay mismatch")
    scores = [f.queries @ f.docs.T, f.queries.float() @ f.docs.float().T]
    for key, values in zip(("float64", "float32"), scores):
        order = values.argsort(descending=True, stable=True)[:, :k]
        if portable and key == "float32":
            print(r["case"], "float32 order matches", matches(order.tolist(), r[key]), "/", len(q))
        else:
            require(order.tolist() == r[key], "float target drift")
    if not portable:
        require((scores[0]-scores[1]).abs().amax(1).tolist() == r["max_abs_error"], "score drift")


def render(records, plan):
    docs = ["# CPU measurements", "",
            f"Source `{plan['revision']}` · [plan](raw/plan.json) · " +
            " · ".join(f"[r{i}/t{j}](raw/rep{i}-t{j}.jsonl)" for i, j in sorted(plan["jobs"])), ""]
    trials = [r for rows in records.values() for r in rows]
    total = sum(r["certificates"] for r in trials)
    paired = sum(len(r["samples"])*r["params"]["batch"] for r in trials)
    docs += [f"{len(trials)} completed trials, 0 failed, 0 skipped. {total:,} intervals audited. "
             f"All {paired:,} timed certified query outputs matched the exhaustive reference "
             "in ordered IDs and integer scores. Timed passes reuse queries.", "",
             "## Matched inference", "",
             "Latency is pooled per batch in milliseconds. P95 uses nearest rank. Q/s divides "
             "total timed queries by total seconds. Work is the mean fraction of rows scored "
             "exactly. Full counts queries with no pruning. Agreement counts complete ordered "
             "ID and score matches. Recall compares ID sets to canonical top-k. Quality and "
             "work use one copy of each identical repeated fixture.", "",
             "|Case|Method|Batches|P50 ms|P95 ms|Q/s|Work %|Full|Agreement|Recall %|",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, rows in records.items():
        r = rows[0]
        n, b = r["params"]["n"], r["params"]["batch"]
        size = len(r["gold"])
        for m in METHODS:
            times = sorted(s["ns"][m] for a in rows for s in a["samples"])
            counts = r["evaluations"][m]
            pairs = r["rankings"][m]
            rec = recall(map(ids, pairs), map(ids, r["gold"]))
            docs.append(f"|{name}|{m}|{len(times)}|{median(times)/1e6:.3f}|"
                        f"{times[math.ceil(.95*len(times))-1]/1e6:.3f}|"
                        f"{b*len(times)*1e9/sum(times):.1f}|{100*mean(counts)/n:.3f}|"
                        f"{counts.count(n)}/{size}|{matches(pairs, r['gold'])}/{size}|{100*rec:.2f}|")
    docs += ["", "## Floating-point targets and held-out relevance", "",
             "F32 order counts exact ID-sequence matches against F64. Max error is the largest "
             "absolute dot difference. R is percentage recall against F64. P is topic precision "
             "at k in percent. C denotes canonical exact and certified, S the shortlist. "
             "The last three columns split C precision by query type.", "",
             "|Case|F32 order|Max error|R F32|R C|R S|P F64|P C|P S|P cluster|P near|P shift|",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, rows in records.items():
        r = rows[0]
        a, b = r["float32"], r["float64"]
        c, s = (list(map(ids, r["rankings"][m])) for m in ("exact", "shortlist"))
        vals = [recall(order, b) for order in (a, c, s)] + [precision(r, z) for z in (b, c, s)]
        vals.extend(precision(r, c, group) for group in ("cluster", "near", "shift"))
        docs.append(f"|{name}|{matches(a,b)}/{len(a)}|{max(r['max_abs_error']):.3g}|" +
                    "|".join(f"{100*v:.2f}" for v in vals) + "|")
    docs += ["", "## Preparation and memory", "",
             "Median milliseconds for generation, corpus encoding, query encoding, index build "
             "and a separate instrumented interval/mask pass per batch. Workspace allocation "
             "uses median microseconds per method (exact / certified / shortlist). Tensor "
             "payloads use KiB. RSS is the maximum observed process peak in MiB, shared "
             "across methods and cumulative within each worker.", "",
             "|Case|Gen|Encode X|Encode Q|Build|Intervals|Alloc µs|Int16|Codes + R|F64 X|Scratch|Peak RSS|",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, rows in records.items():
        mem = rows[0]["bytes"]
        prep = [median(a[key] for a in rows) for key in
                ("generation_ns", "encode_ns", "query_encode_ns", "build_ns")]
        prep.append(median(v for a in rows for v in a["diagnostic_ns"]))
        alloc = " / ".join(f"{median(a['allocation_ns'][m] for a in rows)/1e3:.1f}" for m in METHODS)
        docs.append(f"|{name}|" + "|".join(f"{v/1e6:.3f}" for v in prep) +
                    f"|{alloc}|{mem['canonical']/1024:g}|{(mem['codes']+mem['residual'])/1024:g}|"
                    f"{mem['float_docs']/1024:g}|{mem['scratch']/1024:g}|"
                    f"{max(a['bytes']['peak_rss'] for a in rows)/2**20:.1f}|")
    return "\n".join(docs) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--check", type=Path)
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--portable", action="store_true")
    args = parser.parse_args()
    records, plan = load(args.folder)
    if args.audit:
        for rows in records.values():
            replay(rows[0], args.portable)
    table = render(records, plan)
    if args.check:
        require(args.check.read_bytes() == table.encode(), "stale table")
        print("Verified paired records and table" + (" with numerical replay" if args.audit else ""))
    else:
        sys.stdout.buffer.write(table.encode())


if __name__ == "__main__":
    main()

# Certified Retrieval

[![CPU verification](https://github.com/yunuskula/certified-retrieval/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/yunuskula/certified-retrieval/actions/workflows/ci.yml)

A CPU experiment in how much exact embedding scoring a quantized screen can safely avoid. A frozen PyTorch encoder produces dense vectors. The index keeps their canonical int16 representation alongside int8 codes and a residual per row. Search reranks every candidate whose upper bound could enter the exact top-k.

**The screen saved dot products but lost time.** On the [base fixture](evidence/raw/rep0-t1.jsonl), certified search scored **13.345%** of rows exactly. Median batch latency was **3.536 ms** against **1.847 ms** for blocked exact search. The latter had lower median latency in every tested configuration. [All timing records and aggregation](evidence/RESULTS.md#matched-inference) · [Raw workers](evidence/raw/)

![Median batch latency for exact and certified search across nine configurations](evidence/latency.svg)

## How the certificate works

1. Normalize each finite embedding and round to signed int16 with ties to even and saturation. Rank by descending integer dot product, then ascending document ID.
2. Store the original row $x$ and its int8 approximation $s c$, using one power-of-two scale. Compute $R=\sum_i |x_i-s c_i|$ **after** clipping the codes.
3. Scan blocks in reverse ID order. By the triangle inequality, $q\cdot x \le s(q\cdot c)+\max_i |q_i|R$. Once the exact heap is full, discard a row only if its upper bound is below the kth score. Equality stays eligible because a smaller ID wins. Overlapping intervals can force a full scan.

For example, at scale 256, scalar rows 0, 1 and 2 all round to code zero. For query 1 a two-row shortlist keeps IDs 0 and 1, losing the true winner. The [demo](retrieval/__main__.py) shows how certification recovers ID 2.

**The guarantee covers canonical int16 scores and ordered IDs.** Encoding can change the float64 neighbors. The CPU binary64 kernel evaluates integer products exactly within the [proved arithmetic bounds](DESIGN.md#arithmetic-limits). D is capped at 4096, the absolute product sum at 2⁴², and all interval endpoints fit int64.

## Verification and measured behavior

The [Python integer oracle](retrieval/reference.py) checks tiny exhaustive and seeded cases. Three [deliberate defects](tests/test_engine.py) each select a known wrong winner through signed overflow, an underestimated residual or premature tie pruning. The benchmark independently scores every row with direct int64 products and sorts by score and ID. The timed query count includes repeated passes.

|Question|Observed result|Evidence|
|---|---|---|
|Did certification preserve the canonical ranking?|All 1,296 timed query outputs matched ordered IDs and scores. The audit checked 1,966,080 intervals across repetitions.|[Paired records](evidence/raw/) · [Recomputed totals](evidence/RESULTS.md)|
|Can a fixed shortlist fail?|At scale 1024 it matched only 4 of 16 ordered rankings, with 80% canonical recall.|[Coarse trial](evidence/raw/rep1-t1.jsonl) · [Comparison](evidence/RESULTS.md#matched-inference)|
|When does pruning collapse?|At scale 1, clipping forced full rescoring on 15 of 16 queries.|[Saturation trial](evidence/raw/rep2-t1.jsonl)|
|Does a certificate settle float or topic quality?|On the larger corpus, canonical recall against float64 was 98.75%. With weak topic separation, canonical topic precision was 21.25%.|[Float targets and labels](evidence/raw/rep0-t1.jsonl) · [Quality](evidence/RESULTS.md#floating-point-targets-and-held-out-relevance)|

![Fraction scored exactly by certified search and canonical recall of the fixed shortlist](evidence/screening.svg)

Both charts use the [same raw trials](evidence/raw/) as the [tables](evidence/RESULTS.md). The [plan](evidence/raw/plan.json) changes one factor at a time from 4,096 rows, 64 dimensions, k = 5, batch size 4 and one CPU thread. The coarse scan still touches every coordinate. Interval checks and per-query gathers add work even when most exact dots disappear.

### Limits

The reference machine was a Windows laptop-class Intel Core i5-13500HX CPU using [PyTorch CPU and Intel MKL](evidence/raw/rep0-t1.jsonl). These are small, warm synthetic workloads. Topic precision reflects generated labels. The intentionally correlated near ties and shifted queries cannot establish production relevance. [Numerical proof, failure cases, memory and protocol](DESIGN.md) explain what transfers to other inputs.

## Reproduce locally

Use Windows x64, PowerShell 7.7.0, Git 2.56.0.windows.4, CPython 3.13.5 and [uv 0.13.9](https://github.com/astral-sh/uv). The recorded Python build came from Anaconda. The [hash lock](requirements.lock) covers direct and transitive runtime packages. Run these commands from the repository's parent with Python available on PATH. A full local clone retains the measured commit.

```powershell
git clone https://github.com/yunuskula/certified-retrieval.git ./certified-check
Set-Location ./certified-check
uv venv --python 3.13.5 .venv
$py = ".\.venv\Scripts\python.exe"
uv pip sync --python $py --require-hashes --only-binary :all: --index https://download.pytorch.org/whl/cpu requirements.lock
& $py -m retrieval verify
& $py -m retrieval demo
```

The first sync needs public wheel access or a populated cache. Verification runs offline, including a small matched smoke trial, exhaustive and randomized checks, targeted mutations and table regeneration. The demo prints the winning ID, score and exact count for a case where coarse ties hide the winner.

Run `./ci.ps1` for strict replay on the measurement host. It verifies the environment, tests, numerical replay, byte-identical tables and charts, unchanged measured implementation and Git integrity.

The [first hosted run](https://github.com/yunuskula/certified-retrieval/actions/runs/49042513826) produced a different binary64 fixture digest despite requesting AVX2. The [Windows job](.github/workflows/ci.yml) sets `RETRIEVAL_PORTABLE=1`. It checks a small fixture rounded at 10⁻⁸ and exact canonical hashes for every configuration, recomputes every integer ranking and certificate, and requires float64 target order parity while reporting float32 order agreement. It leaves bitwise float fixture and per-query float error reproduction to strict local replay. The benchmark itself always requires the original preflight hash.

### Inspect or regenerate evidence

```powershell
# Rebuild the published table and replay correctness without collecting new timings.
& $py -m retrieval.report evidence/raw --audit --check evidence/RESULTS.md
& $py -m retrieval.charts  # Regenerate both tracked SVGs from evidence/raw

# Full suite, from a clean revision. Choose a fresh destination on each invocation.
& $py -m retrieval benchmark runs/raw
& $py -m retrieval.report runs/raw --audit > runs/RESULTS.md
```

The [experiment plan](evidence/raw/plan.json) and raw JSONL headers name the measured Git revision. Every process writes its environment, seeds, digests, configuration order, paired samples and final state. The [report generator](retrieval/report.py) rejects incomplete pairs, drift and mismatches. A new run has different timings.

## Review guide

- [Index and search](retrieval/engine.py) implement the fixed-point contract, bounded workspaces, heap and all three strategies.
- [Fixtures](fixtures/) and [generation](retrieval/data.py) pin the untrained encoder, topic generator and tiny analytic examples.
- [Independent oracle](retrieval/reference.py), [mutation controls](tests/test_engine.py) and [record checks](tests/test_records.py) isolate numerical and reporting faults.
- [Experiment driver](retrieval/bench.py) matches requests and records preparation, memory and latency separately.

## Scope, credit and license

This is independent portfolio evidence for the AfterQuery Software Engineering Expert role. It demonstrates implementation, fault isolation, review of mathematical assumptions and asynchronous handoff through runnable checks and a decision record. It makes no employment or credential claim.

**AI contribution.** The owner supplied the specification and constraints. OpenAI Codex implemented the algorithms, generated the original synthetic fixtures and checkpoint, wrote and executed the tests and experiments, reviewed the results and prepared the documentation and local commits. No independent human review is claimed.

The evidence design draws on the independent reference and fault sensitivity checks in [mini-serve](https://github.com/chipontix/mini-serve) and matched baselines in [kv-cache-bench](https://github.com/chipontix/kv-cache-bench). No code, data or measurements were imported from them. [PyTorch](https://pytorch.org/get-started/previous-versions/) supplies CPU tensor operations, [NumPy](https://numpy.org/) exposes bytes for fixture hashes and [psutil](https://pypi.org/project/psutil/7.0.0/) reports process memory. [MIT](LICENSE) covers the original work. External packages retain their own licenses.

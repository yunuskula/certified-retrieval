# Certified Retrieval

A CPU experiment in how much exact embedding scoring a quantized screen can safely avoid. A frozen PyTorch encoder produces dense vectors. The index keeps their canonical int16 representation alongside int8 codes and a residual per row. Search reranks every candidate whose upper bound could enter the exact top-k.

**The screen saved dot products but lost time.** On the [base fixture](evidence/raw/rep0-t1.jsonl), certified search scored **13.345%** of rows exactly. Median batch latency was **3.536 ms** against **1.847 ms** for blocked exact search. The latter had lower median latency in every tested configuration. [All timing records and aggregation](evidence/RESULTS.md#matched-inference) · [Raw workers](evidence/raw/)

|Question|Observed result|Evidence|
|---|---|---|
|Did certification preserve the canonical ranking?|All 1,296 timed query outputs matched ordered IDs and scores. The audit checked 1,966,080 intervals across repetitions.|[Paired records](evidence/raw/) · [Recomputed totals](evidence/RESULTS.md)|
|Can a fixed shortlist fail?|At scale 1024 it matched only 4 of 16 ordered rankings, with 80% canonical recall.|[Coarse trial](evidence/raw/rep1-t1.jsonl) · [Comparison](evidence/RESULTS.md#matched-inference)|
|When does pruning collapse?|At scale 1, clipping forced full rescoring on 15 of 16 queries.|[Saturation trial](evidence/raw/rep2-t1.jsonl)|
|Does a certificate settle float or topic quality?|On the larger corpus, canonical recall against float64 was 98.75%. With weak topic separation, canonical topic precision was 21.25%.|[Float targets and labels](evidence/raw/rep0-t1.jsonl) · [Quality](evidence/RESULTS.md#floating-point-targets-and-held-out-relevance)|

The reference machine was a Windows laptop-class Intel Core i5-13500HX CPU using [PyTorch CPU and Intel MKL](evidence/raw/rep0-t1.jsonl). These are small, warm synthetic workloads. [Numerical proof, failure cases, memory and protocol](DESIGN.md) explain what transfers to other inputs.

## Reproduce locally

Use Windows x64, PowerShell 7.7.0, Git 2.56.0.windows.4, CPython 3.13.5 and [uv 0.13.9](https://github.com/astral-sh/uv). The recorded Python build came from Anaconda. The [hash lock](requirements.lock) covers direct and transitive runtime packages. Run these commands from the repository's parent with Python available on PATH. A full local clone retains the measured commit.

```powershell
git clone --no-local ./certified-retrieval ./certified-check
Set-Location ./certified-check
uv venv --python 3.13.5 .venv
$py = ".\.venv\Scripts\python.exe"
uv pip sync --python $py --require-hashes --only-binary :all: --index https://download.pytorch.org/whl/cpu requirements.lock
& $py -m retrieval verify
& $py -m retrieval demo
```

The first sync needs public wheel access or a populated cache. Verification runs offline, including a small matched smoke trial, exhaustive and randomized checks, targeted mutations and table regeneration. The demo prints the winning ID, score and exact count for a case where coarse ties hide the winner.

For the compact local CI profile on a clean `main` checkout, run `./ci.ps1`. The expected checks are **windows-cpu / verify**, **windows-cpu / replay** and **windows-cpu / provenance**. They require a locked environment, numerical replay with byte-identical tables, an unchanged measured implementation and a clean Git integrity check. No hosted runner is configured.

### Inspect or regenerate evidence

```powershell
# Rebuild the published table and replay correctness without collecting new timings.
& $py -m retrieval.report evidence/raw --audit --check evidence/RESULTS.md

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

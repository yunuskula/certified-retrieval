# Numerical contract and experiment design

## What the index promises

[Search](retrieval/engine.py) accepts a dense strided CPU int16 corpus of shape N × D and a matching batch of Q queries. D is in [1, 4096], Q in [1, 256], and the row block L in [1, 8192]. Shapes must fit available memory and PyTorch indexing. IDs are zero-based input row positions. For a nonnegative Python integer k, return min(k, N) pairs per query, ordered by descending signed dot product then ascending ID. An empty corpus or k = 0 gives empty lists. A zero query selects the lowest IDs. Invalid inputs raise an exception. Treat the index snapshot as immutable and give concurrent callers separate workspaces.

**Encoding boundary.** Retain the original float64 embeddings for quality analysis. For float32 or float64 inputs reject the whole matrix if any entry is NaN or infinite. Convert to binary64, divide each nonzero row by its largest absolute coordinate, then by its Euclidean norm. Zero rows stay zero. Multiply by 32768, round nearest with ties to even, saturate to [−32768, 32767] and cast. Thus +1 saturates while −1 is representable. Floating normalization and rounding can move neighbors. The guarantee starts at the resulting integer rows. It also covers arbitrary int16 inputs.

## Why pruning preserves every answer

Use one scale s from {1, 2, 4, …, 4096} throughout the index. For each document x store

```text
c = clamp(round_even(x / s), −128, 127)
r = x − s c                     R = Σ |rᵢ|
a = s Σ qᵢ cᵢ                   B = maxᵢ |qᵢ| R
```

Power-of-two division of these small integers is exact in binary64. The residual uses the **clamped** code, so saturation is covered. Expanding the canonical score gives q·x = a + q·r. The triangle inequality gives |q·r| ≤ Σ |qᵢ||rᵢ| ≤ B. Hence [a − B, a + B] contains every true score.

The min-heap holds the best k exact keys (score, −ID) seen so far, with the weakest key at its root. Until full, evaluate every row. Thereafter keep a row if its best possible key (a + B, −ID) could beat the root. Blocks run from the largest offset down. All new IDs precede all old ones, so equality must survive. A single threshold snapshot per block is safe because the root can only improve. Stable local sorting of survivors by score preserves their increasing ID order. Any item below local rank k already has k better witnesses in its own block. Merging the local winners therefore restores the heap invariant. Induction over blocks proves the final ordering. With fully overlapping bounds the same algorithm scores every row.

The blocked **exact** path uses the same input, batch, block size, stable selection, heap, workspace size and binary64 product kernel, with no screen. The **shortlist** path keeps min(2k, N) coarse winners before exact reranking. Multiplication by positive s leaves coarse order unchanged. The shortlist has no exclusion proof. In the [demo](retrieval/__main__.py), documents 0, 1, 2 all have code zero. A width-two shortlist discards ID 2, the true winner for query 1.

### Arithmetic limits

Let M = 2¹⁵. All operands are widened before absolute value, subtraction and multiplication, including −32768. For all supported inputs,

|Quantity|Upper bound on magnitude|
|---|---|
|Absolute product sum for canonical dot|D M² ≤ 2⁴²|
|Absolute product sum for code dot|D M 128 ≤ 2³⁴|
|Scaled center|4096 · 2³⁴ = 2⁴⁶|
|One residual|M + 4096 · 128 = 17 M|
|R|17 · 2²⁷|
|B|17 · 2⁴²|
|Either endpoint|33 · 2⁴² < 2⁴⁸|

Integer bounds and score conversions fit signed int64. Returned scores are Python integers. For either dot, every product and every partial sum in any ordinary reduction order is an integer strictly within binary64's consecutive integer range through 2⁵³. A fused multiply-add is also exact here. This argument assumes ordinary IEEE binary64 dot reductions, without lossy transformations. [The kernel](retrieval/engine.py) explicitly checks strided CPU float64 inputs and output, disables CPU autocast around `torch.mm` and supplies its own output buffer. The recorded [backend](evidence/raw/rep0-t1.jsonl) used CPU MKL. There is no inference claim for GPU, reduced precision, custom dispatch or unverified libraries. A binary64 type check alone cannot prove a vendor implementation correct.

### Cost and storage

Index construction takes O(ND) work and uses vectorized O(ND) temporary storage. The persistent retrieval payload is 2ND bytes of canonical rows, ND bytes of codes and 8N bytes of residuals. The experiment separately retains original embeddings and reference tensors. Inference widens one block at a time. The default L = 512 amortizes calls while limiting the first unpruned block and workspace. It was chosen in advance, without a tuning sweep.

For each query, scanning costs O(ND), forming bounds O(N) after one O(D) query maximum, and E exact evaluations cost O(ED). Stable block sorting costs at most O(E log(L+1)) on certified survivors. At most E heap updates cost O(E log(k+1)), with a final O(k log(k+1)) ordering for effective k. Exact search uses E = N and omits the coarse pass. Shortlisting sorts N coarse items across blocks, merges at width 2k, then reranks at most 2k rows. The evaluation-only float and int64 references may materialize full score lists.

Each reusable workspace reserves 8(LD + QL + L) bytes. Runtime also includes a widened query batch, an int16 gather of at most LD elements, block masks, bounds, indices and sorting temporaries, and O(Qk) heap/output entries. Live search scratch is O(LD + QD + QL + Qk) plus library internals. [Payload and peak RSS](evidence/RESULTS.md#preparation-and-memory) are different measures. RSS includes the interpreter, allocator, references and all strategies.

## How faults are exposed

[The oracle](retrieval/reference.py) uses Python integers, direct products and a complete lexicographic sort. [Small tests](tests/test_engine.py) enumerate every two-row corpus and query over {−1, 0, 1}² for k in {1, 2}. Seeded differential shapes, extreme cancellation, maximum width, zero queries, duplicates, chunk tails and invalid values extend coverage. [Selection tests](tests/test_selection.py) also cross-check every int16 code at each allowed scale with Python quotient and remainder.

Three [mutations](tests/test_engine.py) change the live decision logic with a block of one and k = 1. Each test first checks the intact result against the oracle, then requires the specific wrong answer.

|Injected fault|Rows in ID order and query|Failure|
|---|---|---|
|Take absolute value in int16|−1, 0 with q = −32768|A negative radius hides score 32768 and leaves ID 1 at zero.|
|Halve the residual sum|3, 2 with q = 1|The first row's upper bound falls below 2 and ID 1 survives.|
|Drop upper-bound equality|256, 256 with q = 1|ID 1 arrives first and incorrectly retains the tie.|

For every recorded trial the independent audit multiplies and sums int64 rows directly and sorts with Python. It checks each interval against the corresponding true score and compares every timed exact and certified output to this reference. A separate exhaustive coarse ordering validates the shortlist, and Python dots check its returned scores. Repeated outputs must agree before being stored once. [Replay](retrieval/report.py) checks repetition parity and regenerates each distinct configuration without timing it.

## Fixture and measurement protocol

[topics-v1](retrieval/data.py) uses a CPU generator seeded with 28119. Sixteen latent Gaussian topics define document labels by ID modulo 16. Add independent unit Gaussian noise to scaled topic centers. The frozen [checkpoint](fixtures/encoder.json) contains a 16 × 16 matrix drawn row-major with Python `random.Random(391).randint(-9, 9)`. Divide by 32, project each tile, apply tanh and normalize. No training or external data is involved. SHA-256 covers the file bytes and, separately, each ordered tensor stream with dtype, shape and contiguous native bytes on little-endian x64.

Each fixture has sixteen held-out queries, one per topic. Eight are ordinary samples. Four share a latent anchor with two independently perturbed documents, deliberately inducing near ties. Four receive additional noise of standard deviation seven and a shift of three. These shifted queries retain their generating labels even when nearly unrecognizable. The near group is intentionally correlated with corpus rows. Topic precision measures agreement with generated labels and does not establish real-world semantic utility.

Float64 target scores use the saved embeddings. Float32 scores use the same embeddings cast before multiplication. Both use stable ID ties. Recall@k is mean set overlap divided by k. Topic precision@k is the fraction of returned documents sharing each query's topic. Neither tests integer correctness. [Quality results](evidence/RESULTS.md#floating-point-targets-and-held-out-relevance) show that a float32 order change can leave set recall unchanged.

The [plan](evidence/raw/plan.json) varies one factor at a time from the base case. Each repetition and thread setting gets a fresh process, with one inter-op thread, fixed OMP/MKL settings, deterministic algorithms and a fixture preflight. Within a process, seeded permutations vary configuration, warmup method, batch and measured method order. Two warmups per method precede three measured passes. Timing uses synchronous CPU wall time from `perf_counter_ns`. Encoding, index creation and reusable workspace allocation are separate. Inference includes transient allocation, Python selection and result construction. A separate instrumented pass sums interval and candidate selection time, excluding the coarse dot and exact rerank. It includes timer overhead. There is no core pinning, clock control or claim of statistical significance.

[Recorded results](evidence/RESULTS.md) show why the distinction matters. Separated clusters often put most upper bounds below a strong early threshold. Saturating codes inflate residuals and largely defeat pruning. The coarse pass still touches every coordinate. Per-query gathers, interval operations and heap work plausibly explain the slower certified path, although the experiment does not isolate every cost. A second thread also increased median latency on this workload. No speedup or extrapolation to production traffic follows.

The driver refuses an existing output directory or dirty source checkout. It flushes each completed case. A worker error records its exception type and source locations, then stops the run. Compare the plan to completed workers to identify outstanding work after a crash. Preserve partial logs, fix the cause and use a fresh directory. The report refuses partial suites and stale tables. All evidence is plain UTF-8 JSON or JSONL and Markdown.

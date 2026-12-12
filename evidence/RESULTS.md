# CPU measurements

Source `4d9c11fa477559530c1365417df81f097fef4bee` · [plan](raw/plan.json) · [r0/t1](raw/rep0-t1.jsonl) · [r0/t2](raw/rep0-t2.jsonl) · [r1/t1](raw/rep1-t1.jsonl) · [r1/t2](raw/rep1-t2.jsonl) · [r2/t1](raw/rep2-t1.jsonl) · [r2/t2](raw/rep2-t2.jsonl)

27 completed trials, 0 failed, 0 skipped. 1,966,080 intervals audited. All 1,296 timed certified query outputs matched the exhaustive reference in ordered IDs and integer scores. Timed passes reuse queries.

## Matched inference

Latency is pooled per batch in milliseconds. P95 uses nearest rank. Q/s divides total timed queries by total seconds. Work is the mean fraction of rows scored exactly. Full counts queries with no pruning. Agreement counts complete ordered ID and score matches. Recall compares ID sets to canonical top-k. Quality and work use one copy of each identical repeated fixture.

|Case|Method|Batches|P50 ms|P95 ms|Q/s|Work %|Full|Agreement|Recall %|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
|base|exact|36|1.847|2.389|2105.6|100.000|16/16|16/16|100.00|
|base|certified|36|3.536|5.709|1053.8|13.345|0/16|16/16|100.00|
|base|shortlist|36|2.205|4.175|1643.2|0.244|0/16|15/16|97.50|
|more-docs|exact|36|3.752|6.198|997.7|100.000|16/16|16/16|100.00|
|more-docs|certified|36|6.818|11.081|547.7|6.886|0/16|16/16|100.00|
|more-docs|shortlist|36|4.136|6.692|924.8|0.122|0/16|14/16|96.25|
|wider|exact|36|2.060|7.097|1585.4|100.000|16/16|16/16|100.00|
|wider|certified|36|3.914|8.576|852.3|14.072|0/16|16/16|100.00|
|wider|shortlist|36|2.374|5.764|1481.1|0.244|0/16|11/16|92.50|
|larger-k|exact|36|2.086|4.179|1674.6|100.000|16/16|16/16|100.00|
|larger-k|certified|36|3.960|8.495|885.4|15.414|0/16|16/16|100.00|
|larger-k|shortlist|36|2.783|4.557|1339.2|1.562|0/16|15/16|99.80|
|single|exact|144|0.733|1.305|1238.6|100.000|16/16|16/16|100.00|
|single|certified|144|1.177|1.745|780.6|13.345|0/16|16/16|100.00|
|single|shortlist|144|0.845|1.330|1083.0|0.244|0/16|15/16|97.50|
|two-threads|exact|36|2.822|7.158|1125.8|100.000|16/16|16/16|100.00|
|two-threads|certified|36|5.866|14.097|553.6|13.345|0/16|16/16|100.00|
|two-threads|shortlist|36|3.629|8.309|949.8|0.244|0/16|15/16|97.50|
|mixed|exact|36|1.841|3.292|1964.5|100.000|16/16|16/16|100.00|
|mixed|certified|36|3.376|5.866|1069.8|13.037|0/16|16/16|100.00|
|mixed|shortlist|36|2.201|3.852|1650.4|0.244|0/16|16/16|100.00|
|coarse|exact|36|1.939|5.195|1666.2|100.000|16/16|16/16|100.00|
|coarse|certified|36|3.854|7.452|925.9|16.048|0/16|16/16|100.00|
|coarse|shortlist|36|2.314|4.829|1452.9|0.244|0/16|4/16|80.00|
|saturated|exact|36|1.828|4.279|1948.8|100.000|16/16|16/16|100.00|
|saturated|certified|36|4.946|11.306|725.2|99.971|15/16|16/16|100.00|
|saturated|shortlist|36|2.177|6.145|1559.9|0.244|0/16|3/16|65.00|

## Floating-point targets and held-out relevance

F32 order counts exact ID-sequence matches against F64. Max error is the largest absolute dot difference. R is percentage recall against F64. P is topic precision at k in percent. C denotes canonical exact and certified, S the shortlist. The last three columns split C precision by query type.

|Case|F32 order|Max error|R F32|R C|R S|P F64|P C|P S|P cluster|P near|P shift|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|base|15/16|3.68e-07|100.00|100.00|97.50|88.75|88.75|88.75|100.00|100.00|55.00|
|more-docs|13/16|3.85e-07|100.00|98.75|95.00|91.25|91.25|91.25|100.00|100.00|65.00|
|wider|15/16|5.26e-07|100.00|100.00|92.50|88.75|88.75|88.75|100.00|100.00|55.00|
|larger-k|15/16|3.68e-07|100.00|100.00|99.80|88.48|88.48|88.48|100.00|100.00|53.91|
|single|15/16|3.68e-07|100.00|100.00|97.50|88.75|88.75|88.75|100.00|100.00|55.00|
|two-threads|15/16|3.68e-07|100.00|100.00|97.50|88.75|88.75|88.75|100.00|100.00|55.00|
|mixed|13/16|2.34e-07|100.00|100.00|100.00|21.25|21.25|21.25|20.00|45.00|0.00|
|coarse|15/16|3.68e-07|100.00|100.00|80.00|88.75|88.75|88.75|100.00|100.00|55.00|
|saturated|15/16|3.68e-07|100.00|100.00|65.00|88.75|88.75|88.75|100.00|100.00|55.00|

## Preparation and memory

Median milliseconds for generation, corpus encoding, query encoding, index build and a separate instrumented interval/mask pass per batch. Workspace allocation uses median microseconds per method (exact / certified / shortlist). Tensor payloads use KiB. RSS is the maximum observed process peak in MiB, shared across methods and cumulative within each worker.

|Case|Gen|Encode X|Encode Q|Build|Intervals|Alloc µs|Int16|Codes + R|F64 X|Scratch|Peak RSS|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|base|11.804|1.981|0.096|1.373|0.946|21.3 / 28.3 / 18.4|512|288|2048|276|219.9|
|more-docs|25.881|4.213|0.117|3.013|2.003|106.9 / 91.9 / 87.2|1024|576|4096|276|219.9|
|wider|28.300|4.332|0.122|3.119|0.949|188.6 / 22.8 / 21.8|1024|544|4096|532|217.9|
|larger-k|14.028|2.555|0.110|2.848|0.961|30.3 / 55.6 / 32.1|512|288|2048|276|219.9|
|single|21.436|3.893|0.181|3.125|0.252|48.5 / 23.5 / 23.5|512|288|2048|264|219.9|
|two-threads|12.089|2.303|0.131|1.542|1.137|24.3 / 34.9 / 17.2|512|288|2048|276|201.1|
|mixed|11.580|1.847|0.091|1.523|0.960|14.7 / 24.9 / 22.3|512|288|2048|276|219.9|
|coarse|11.706|1.869|0.099|1.723|0.973|18.6 / 22.8 / 27.6|512|288|2048|276|219.9|
|saturated|11.643|2.061|0.109|2.108|1.094|22.9 / 28.0 / 22.0|512|288|2048|276|219.9|

| Check | Result |
|---|---|
| Runs in the tables / planned | 120 / 120 |
| Attempts made / valid | 120 / 120 |
| Pairs with a valid result / planned | 60 / 60 |
| Measured requests / failed | 60,000 / 0 |
| Preemptions | 0 |
| Runs whose cache-hit tokens equal the designed number exactly | 120 of 120 |
| Runs whose peak number of requests in flight equals the concurrency | 120 of 120 |
| Sessions / GPUs | 1 / 1 |
| Pairs that started with the cache on | 30 of 60 |
| Largest spread of the pair ratios of one condition | 1.54% (prefix 4096, concurrency 128) |
| Throughput: spread over the 3 rounds, median / largest | 0.12% / 1.51% (prefix 4096, concurrency 128, cache on) |
| TPOT p50: spread over the 3 rounds, median / largest | 0.57% / 7.19% (prefix 0, concurrency 128, cache off) |
| TTFT p50: spread over the 3 rounds, median / largest | 4.05% / 44.20% (prefix 0, concurrency 128, cache off) |
| TTFT p99: spread over the 3 rounds, median / largest | 3.35% / 38.05% (prefix 2048, concurrency 8, cache off) |
| Pair ratio relative to its condition, cache off first / cache on first | 1.0003 / 0.9997 |
| Pair ratio relative to its condition, by round | 1.0006 / 0.9997 / 0.9997 |

Spread = (max - min) / median of the 3 runs of one condition and cache mode.

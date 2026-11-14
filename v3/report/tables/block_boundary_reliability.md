| Check | Result |
|---|---|
| Runs in the tables / planned | 24 / 24 |
| Attempts made / valid | 24 / 24 |
| Pairs with a valid result / planned | 12 / 12 |
| Measured requests / failed | 12,000 / 0 |
| Preemptions | 0 |
| Runs whose cache-hit tokens equal the designed number exactly | 24 of 24 |
| Runs whose peak number of requests in flight equals the concurrency | 24 of 24 |
| Sessions / GPUs | 1 / 1 |
| Pairs that started with the cache on | 6 of 12 |
| Largest spread of the pair ratios of one condition | 0.51% (prefix 2048, concurrency 32) |
| Throughput: spread over the 3 rounds, median / largest | 0.13% / 0.48% (prefix 2048, concurrency 32, cache on) |
| TPOT p50: spread over the 3 rounds, median / largest | 1.39% / 4.19% (prefix 2047, concurrency 32, cache on) |
| TTFT p50: spread over the 3 rounds, median / largest | 6.43% / 17.68% (prefix 2047, concurrency 32, cache on) |
| TTFT p99: spread over the 3 rounds, median / largest | 0.49% / 13.36% (prefix 2064, concurrency 32, cache on) |
| Pair ratio relative to its condition, cache off first / cache on first | 0.9994 / 1.0006 |
| Pair ratio relative to its condition, by round | 1.0001 / 0.9990 / 1.0010 |

Spread = (max - min) / median of the 3 runs of one condition and cache mode.

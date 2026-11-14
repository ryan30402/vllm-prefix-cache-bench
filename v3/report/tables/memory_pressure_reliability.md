| Check | Result |
|---|---|
| Runs in the tables / planned | 24 / 24 |
| Attempts made / valid | 24 / 24 |
| Pairs with a valid result / planned | 12 / 12 |
| Measured requests / failed | 12,000 / 0 |
| Preemptions | 54 |
| Runs whose cache-hit tokens equal the designed number exactly | 24 of 24 |
| Runs whose peak number of requests in flight equals the concurrency | 24 of 24 |
| Sessions / GPUs | 1 / 1 |
| Pairs that started with the cache on | 6 of 12 |
| Largest spread of the pair ratios of one condition | 0.55% (prefix 4096, concurrency 128) |
| Throughput: spread over the 3 rounds, median / largest | 0.12% / 0.56% (prefix 4096, concurrency 128, cache on) |
| TPOT p50: spread over the 3 rounds, median / largest | 0.27% / 1.22% (prefix 4096, concurrency 128, cache on) |
| TTFT p50: spread over the 3 rounds, median / largest | 0.23% / 1.27% (prefix 4096, concurrency 128, cache on) |
| TTFT p99: spread over the 3 rounds, median / largest | 1.68% / 5.14% (prefix 2048, concurrency 128, cache on) |
| Pair ratio relative to its condition, cache off first / cache on first | 1.0002 / 0.9998 |
| Pair ratio relative to its condition, by round | 1.0003 / 1.0012 / 0.9985 |

Spread = (max - min) / median of the 3 runs of one condition and cache mode.

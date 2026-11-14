| Prefix | gpu_memory_utilization | KV cache tokens | Cache | Output tok/s | Ratio on / off | Running (median) | Waiting (median) | KV usage max | Preemptions (3 runs) | TTFT p50 ms (range) | TPOT p50 ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2048 | 0.9 | 459,936 | off | 252.9 |  | 109 | 17 | 0.58 | 0 | 10,948 (10,947 to 10,949) | 437 |
| 2048 | 0.9 | 459,936 | on | 1,409.7 | 5.5786 (0.36%) | 116 | 0 | 0.11 | 0 | 1,452 (1,452 to 1,458) | 79.8 |
| 2048 | 0.5 | 127,216 | off | 271.0 |  | 51 | 75 | 1.00 | 54 | 35,485 (35,470 to 35,513) | 186 |
| 2048 | 0.5 | 127,216 | on | 1,417.2 | 5.2301 (0.19%) | 116 | 0 | 0.39 | 0 | 1,463 (1,462 to 1,467) | 78.7 |
| 4096 | 0.9 | 459,936 | off | 132.8 |  | 59 | 67 | 0.58 | 0 | 68,359 (68,327 to 68,372) | 446 |
| 4096 | 0.9 | 459,936 | on | 1,151.1 | 8.6547 (0.55%) | 116 | 0 | 0.11 | 0 | 1,766 (1,750 to 1,773) | 98.7 |
| 4096 | 0.5 | 127,216 | off | 148.7 |  | 28 | 99 | 0.98 | 0 | 86,154 (86,146 to 86,172) | 179 |
| 4096 | 0.5 | 127,216 | on | 1,150.5 | 7.7393 (0.34%) | 116 | 0 | 0.41 | 0 | 1,772 (1,765 to 1,786) | 98.6 |

Concurrency 128. Running, waiting and KV usage: samples taken while the server reported at least one running request.
Cell: geometric mean of the pair ratios (spread of the pairs, max - min, relative to the mean).

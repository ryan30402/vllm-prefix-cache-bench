| Concurrency | Running on the server (median) | Output tokens/s | x concurrency 1 | TTFT p50 ms (range) | TPOT p50 ms | E2E p50 s | E2E p99 s | GPU J per 1k output tokens | Later requests that joined a running batch |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 35.4 | 1.0 | 59.8 (58.8 to 60.2) | 28.0 | 3.61 | 3.63 | 8,404 | - |
| 8 | 8 | 255.2 | 7.2 | 236 (226 to 289) | 29.5 | 3.98 | 4.00 | 1,153 | 0% to 15% |
| 32 | 32 | 843.1 | 23.8 | 633 (613 to 656) | 32.5 | 4.77 | 5.08 | 355 | 67% to 85% |
| 128 | 116 | 1,795.5 | 50.7 | 1,172 (1,169 to 1,687) | 60.2 | 8.98 | 12.18 | 164 | 100% |

No shared prefix, cache off: every request has 256 unique prompt tokens and 128 output tokens. Median of 3 runs; range = lowest to highest run.
x concurrency 1 = output tokens/s divided by the value at concurrency 1. Running = the server's own gauge, sampled while requests were running.
Joined a running batch: of the requests sent after the first C, those that received their first token while a request that was already generating when they were sent was still generating. A server that runs each batch to completion before it starts the next would show 0%. `-`: one request at a time.

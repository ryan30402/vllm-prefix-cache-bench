# vLLM prefix caching on one A40: v3 report

This report uses v3 data only (`results_v3/`). Nothing in it comes from the v1
or v2 runs. The rules for reading the numbers were written in
[PROTOCOL.md](PROTOCOL.md) before the runs they apply to. Every table below is
generated from the data by `python v3/bench.py report`, and the tests fail if a
table here differs from the data.

## Summary

Setup: `Qwen/Qwen2.5-7B-Instruct` on one NVIDIA A40 with vLLM 0.33.0. Every
request has a shared prefix of P tokens, 256 unique tokens and 128 output
tokens. The same server settings are measured with prefix caching off and on,
back to back, for 5 prefix lengths and 4 concurrency levels, 3 times each.

- **The gain grows with prefix length and with concurrency.** Output
  throughput with the cache on is 2.80 times the cache-off value at prefix
  2,048 and concurrency 32 (273.0 -> 764.3 tokens/s) and 8.67 times at prefix
  4,096 and concurrency 128 (132.7 -> 1,151.5 tokens/s).
- **Without a shared prefix there is no measurable effect**, in either
  direction: the ratio is 0.9994 to 1.0008 at all four concurrency levels.
- **At concurrency 1 the gain is small** (1.01 to 1.15 times). Time per output
  token is the same with and without the cache (28.0 to 28.4 ms). The cache
  removes prompt computation: median time to first token at prefix 4,096 goes
  from 673 ms to 106 ms.
- **Under load the cache-off server is limited by prompt computation.** The
  prompt tokens it computed per second levelled out at about 4,500 to 5,000,
  whatever the prefix length. With the cache on, the shared prefix is not
  computed again, so the same GPU completes 3.3 to 8.7 times as many requests
  per second at concurrency 128 once the prefix is 1,024 tokens or longer.
- **The numbers are stable.** 168 runs with 84,000 measured requests, all valid
  at the first attempt, no failed request. The three pair ratios of a condition
  differ by at most 1.54%. TTFT percentiles vary far more than throughput and
  are shown with their range.
- **Less KV-cache memory did not hurt the cache-on server** in this workload:
  with one shared prefix it used at most 41% of the smaller cache. This run
  does not test eviction of cached prefixes.
- **The cache can change greedy outputs.** At concurrency 1, where repeated
  runs of the same mode were identical, 8 of 12 English prompts gave a
  different output with the cache on than with it off. Every difference starts
  at a position where the two most likely tokens are almost tied.

Scope: one GPU model, one model, one vLLM version, synthetic prompts with a
single shared prefix, a closed loop with a fixed number of requests in flight,
a warm cache. See [What these results do not show](#7-what-these-results-do-not-show).

## 1. What was measured

| Item | Value |
|---|---|
| Model | `Qwen/Qwen2.5-7B-Instruct`, revision `a09a35458c70` |
| Hardware | one NVIDIA A40, one machine, one session |
| Server | `vllm serve` 0.33.0, a fresh process for every run |
| Server flags | `--max-model-len 8192 --max-num-seqs 256 --max-num-batched-tokens 2048 --gpu-memory-utilization 0.9 --generation-config vllm --seed 0` |
| Load | `vllm bench serve`, `/v1/completions`, closed loop with C requests in flight |
| Decoding | greedy, `--ignore-eos`, exactly 128 output tokens |
| Prompt | P shared prefix tokens + 256 unique tokens (random token ids) |
| One run | 50 warm-up requests, then 500 measured requests |
| Main matrix | P = 0 / 256 / 1,024 / 2,048 / 4,096, C = 1 / 8 / 32 / 128, cache off and on, 3 rounds: 120 runs |

Design points that matter for reading the numbers:

- **Pairs.** Cache off and cache on of one condition are measured directly
  after each other. The result of a condition is the geometric mean of its 3
  pair ratios. Which mode runs first is random and balanced.
- **Warm cache.** The warm-up puts the shared prefix into the cache. No
  measured prompt repeats a prompt that was sent before, so the only reuse is
  the designed prefix. Each run checks this with the server's counters: the
  number of reused tokens must equal the designed number exactly.
- **Validity.** A run counts only if all 500 requests succeeded, the counters
  match, and the number of requests in flight never exceeded C. An invalid
  attempt is kept and repeated; nothing is overwritten.

## 2. Throughput

![Throughput ratio by prefix length and concurrency](report/figures/fig01_speedup_grid.png)

<!-- BEGIN GENERATED: main_speedup -->
| Prefix tokens | Concurrency 1 | Concurrency 8 | Concurrency 32 | Concurrency 128 |
|---|---|---|---|---|
| 0 | 1.0002 (0.02%) * | 1.0000 (0.11%) * | 1.0008 (0.34%) * | 0.9994 (0.24%) * |
| 256 | 1.0097 (0.03%) * | 1.0696 (0.04%) | 1.2237 (0.49%) | 1.5393 (0.14%) |
| 1024 | 1.0365 (0.10%) | 1.2678 (0.21%) | 1.9132 (0.24%) | 3.2780 (0.32%) |
| 2048 | 1.0751 (0.11%) | 1.5368 (0.28%) | 2.7999 (0.04%) | 5.6182 (0.45%) |
| 4096 | 1.1530 (0.22%) | 2.0826 (0.17%) | 4.7063 (0.60%) | 8.6699 (1.54%) |

Cell: geometric mean of the pair ratios (spread of the pairs, max - min, relative to the mean).
`*` within 1% of 1.0: reported as no measurable effect (rule 4). `!` pairs spread over more than 2%: unstable (rule 3).
<!-- END GENERATED: main_speedup -->

Reading, by the rules fixed before the run:

- All four cells without a shared prefix are within 0.1% of 1.0. Turning the
  cache on had no measurable cost when nothing could be reused.
- Prefix 256 at concurrency 1 is 1.0097, inside the 1% band, so it is reported
  as no measurable effect. Its three pairs agree to 0.03%, so the effect is
  probably real and just below the line that was drawn in advance. The rule
  was not changed after seeing the number.
- No cell is unstable. The largest spread of the three pairs is 1.54%.

![Throughput by concurrency](report/figures/fig02_throughput_by_concurrency.png)

<!-- BEGIN GENERATED: main_throughput -->
| Prefix tokens | Concurrency 1 | Concurrency 8 | Concurrency 32 | Concurrency 128 |
|---|---|---|---|---|
| 0 | 35.4 -> 35.4 | 255.2 -> 255.2 | 843.1 -> 844.0 | 1,795.5 -> 1,793.8 |
| 256 | 35.0 -> 35.4 | 238.1 -> 254.7 | 682.2 -> 834.9 | 1,134.6 -> 1,746.1 |
| 1024 | 34.0 -> 35.2 | 198.1 -> 251.1 | 420.9 -> 805.4 | 485.5 -> 1,591.6 |
| 2048 | 32.6 -> 35.0 | 161.6 -> 248.4 | 273.0 -> 764.3 | 252.6 -> 1,419.8 |
| 4096 | 29.9 -> 34.5 | 115.4 -> 240.4 | 147.9 -> 695.1 | 132.7 -> 1,151.5 |

Cell: output tokens per second, cache off -> cache on, median of 3 runs.
<!-- END GENERATED: main_throughput -->

With the cache off and a prefix of 2,048 or 4,096 tokens, throughput is lower
at concurrency 128 than at 32 (273.0 -> 252.6 and 147.9 -> 132.7 tokens/s):
more requests in flight made that server slower. With the cache on, throughput
keeps rising up to concurrency 128 at every prefix length.

![Throughput ratio by prefix length](report/figures/fig03_speedup_by_prefix.png)

## 3. Latency

<!-- BEGIN GENERATED: main_latency_selected -->
| Prefix | Conc. | Cache | TTFT p50 ms (range) | Steady TTFT p50 ms | TTFT p99 ms (range) | TPOT p50 ms | E2E p50 s | E2E p99 s |
|---|---|---|---|---|---|---|---|---|
| 0 | 32 | off | 633 (613 to 656) | 631 | 1,134 (1,068 to 1,143) | 32.5 | 4.77 | 5.08 |
| 0 | 32 | on | 590 (581 to 655) | 587 | 1,130 (1,129 to 1,162) | 32.9 | 4.77 | 5.06 |
| 0 | 128 | off | 1,172 (1,169 to 1,687) | 1,168 | 4,740 (4,605 to 4,760) | 60.2 | 8.98 | 12.18 |
| 0 | 128 | on | 1,150 (1,120 to 1,164) | 1,140 | 4,700 (4,697 to 4,710) | 61.7 | 9.00 | 12.41 |
| 2048 | 32 | off | 1,274 (1,271 to 1,275) | 1,272 | 9,036 (9,015 to 9,039) | 107 | 14.95 | 22.48 |
| 2048 | 32 | on | 596 (590 to 626) | 593 | 1,344 (1,269 to 1,354) | 36.9 | 5.28 | 5.60 |
| 2048 | 128 | off | 10,963 (10,962 to 10,970) | 10,960 | 52,006 (51,991 to 52,006) | 437 | 66.53 | 107.59 |
| 2048 | 128 | on | 1,463 (1,462 to 1,473) | 1,458 | 5,634 (5,460 to 5,711) | 78.7 | 11.52 | 15.55 |
| 4096 | 32 | off | 2,181 (2,174 to 2,181) | 2,180 | 18,231 (18,188 to 18,244) | 201 | 27.71 | 43.76 |
| 4096 | 32 | on | 679 (654 to 683) | 677 | 1,437 (1,332 to 1,478) | 40.4 | 5.82 | 6.14 |
| 4096 | 128 | off | 68,433 (68,399 to 68,456) | 68,437 | 108,614 (108,540 to 108,651) | 447 | 125.21 | 165.38 |
| 4096 | 128 | on | 1,766 (1,468 to 1,779) | 1,743 | 6,690 (6,622 to 6,725) | 99.4 | 14.27 | 18.88 |

Median over the 3 rounds of each run-level percentile; range = lowest to highest round. Steady = requests after the first C, which are sent together.
<!-- END GENERATED: main_latency_selected -->

All 20 conditions: [report/tables/main_latency.md](report/tables/main_latency.md).

![Time to first token](report/figures/fig04_ttft.png)

![Time per output token and end-to-end latency](report/figures/fig05_tpot_e2e.png)

- **Prefix 2,048, concurrency 32.** Median TTFT 1,274 -> 596 ms, median time
  per output token 107 -> 36.9 ms, median end-to-end latency 14.95 -> 5.28 s,
  p99 end-to-end latency 22.48 -> 5.60 s.
- **Prefix 4,096, concurrency 128.** Median TTFT 68.4 s -> 1.8 s, median
  end-to-end latency 125.21 -> 14.27 s. With the cache off most requests wait
  about a minute before their first token.
- **TTFT varies between rounds.** Without a prefix at concurrency 128, median
  TTFT is 1,172 ms (1,169 to 1,687) with the cache off and 1,150 ms (1,120 to
  1,164) with it on. The difference lies inside the range, so it is not
  interpreted (rule 5).
- **p99 TTFT is mostly the start-up burst.** A closed loop sends its first C
  requests together. p99 over 500 requests is about the 6th-slowest request,
  so at C = 32 or 128 it describes that burst, not steady service. The column
  "Steady TTFT p50" leaves the first C requests out.

![Latency against throughput](report/figures/fig06_latency_vs_throughput.png)

Each line follows one server as concurrency rises. With the cache off and a
long prefix the line turns upward and then back to the left: latency keeps
growing while throughput stops growing and then falls.

## 4. Where the gain comes from

<!-- BEGIN GENERATED: main_load_selected -->
| Prefix | Conc. | Cache | Requests/s | Prompt tokens computed/s | Running (median) | Waiting (median) | KV usage max | GPU util. % | GPU power W | GPU J per 1k output tokens |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 128 | off | 14.03 | 3,591 | 116 | 2 | 0.11 | 100 | 294 | 164 |
| 0 | 128 | on | 14.01 | 3,588 | 116 | 0 | 0.10 | 100 | 293 | 164 |
| 256 | 128 | off | 8.86 | 4,538 | 116 | 3 | 0.17 | 100 | 299 | 263 |
| 256 | 128 | on | 13.64 | 3,492 | 116 | 0 | 0.10 | 100 | 299 | 171 |
| 1024 | 128 | off | 3.79 | 4,855 | 124 | 1 | 0.38 | 100 | 299 | 616 |
| 1024 | 128 | on | 12.43 | 3,183 | 113 | 2 | 0.11 | 100 | 297 | 186 |
| 2048 | 128 | off | 1.97 | 4,547 | 109 | 17 | 0.58 | 100 | 299 | 1,184 |
| 2048 | 128 | on | 11.09 | 2,840 | 116 | 0 | 0.11 | 100 | 299 | 211 |
| 4096 | 128 | off | 1.04 | 4,511 | 59 | 67 | 0.58 | 100 | 299 | 2,254 |
| 4096 | 128 | on | 9.00 | 2,303 | 116 | 0 | 0.11 | 100 | 294 | 256 |

Median of 3 runs. Running, waiting, GPU utilisation and power use only the samples taken while the server reported at least one running request.
Prompt tokens computed/s = requests/s x prompt length x (1 - cache hit rate). GPU J per 1k output tokens = GPU power / output tokens per second x 1000; board power of the GPU only, sampled every 2 s.
<!-- END GENERATED: main_load_selected -->

All 20 conditions: [report/tables/main_load.md](report/tables/main_load.md).

![Prompt tokens computed per second](report/figures/fig07_prompt_tokens_computed.png)

What the data shows:

1. **Decoding is not faster.** At concurrency 1, time per output token is the
   same in both modes at every prefix length. Only TTFT changes: 59.8 / 97.4 /
   204 / 356 / 673 ms with the cache off for prefix 0 / 256 / 1,024 / 2,048 /
   4,096, and 59.4 / 62.6 / 71.6 / 82.7 / 106 ms with it on.
2. **With the cache off, prompt computation levels out.** "Prompt tokens
   computed per second" is requests per second times the prompt tokens that
   were not served from the cache. At concurrency 128 it is 4,538 / 4,855 /
   4,547 / 4,511 for prefix 256 / 1,024 / 2,048 / 4,096, and at concurrency 32
   it already reaches 4,914 and 5,027 for the two longest prefixes. So the
   longer the prompt, the fewer requests per second: 8.86 / 3.79 / 1.97 / 1.04.
3. **With the cache on, only the 256 unique tokens are computed.** At
   concurrency 128 that is 2,303 to 3,492 prompt tokens per second, below the
   level where the cache-off server flattens, and the server completes 9.00 to
   13.64 requests per second (14.01 without any prefix).
4. **The GPU is busy in both modes.** While requests were running, GPU
   utilisation was 97 to 100% and GPU power 293 to 299 W in every condition,
   including concurrency 1. These two readings do not tell the conditions
   apart. What differs is the output per unit of GPU time: at prefix 4,096 and
   concurrency 128 the GPU used 2,254 J per 1,000 output tokens with the cache
   off and 256 J with it on.

What is an interpretation, not a measurement: that the level of about 4,500 to
5,000 prompt tokens per second is a limit of prompt computation on this GPU
with these settings. It fits the counters, the request rates and the queue
(with the cache off at prefix 4,096 and concurrency 128, a median of 59
requests were running and 67 were waiting inside the server). It was not
profiled, and `--max-num-batched-tokens`, which is likely to move that level,
was not varied.

### 4.1 Continuous batching without a shared prefix

The row without a shared prefix has nothing to reuse, so it shows what
batching alone does on this server: the same 256 prompt tokens and 128 output
tokens per request, with 1, 8, 32 or 128 requests in flight. vLLM uses
continuous batching: a new request joins the batch that is already running and
does not wait for the other requests to finish.

![Throughput and time per output token by concurrency](report/figures/fig12_batching_scaling.png)

<!-- BEGIN GENERATED: batching_scaling -->
| Concurrency | Running on the server (median) | Output tokens/s | x concurrency 1 | TTFT p50 ms (range) | TPOT p50 ms | E2E p50 s | E2E p99 s | GPU J per 1k output tokens | Later requests that joined a running batch |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 35.4 | 1.0 | 59.8 (58.8 to 60.2) | 28.0 | 3.61 | 3.63 | 8,404 | - |
| 8 | 8 | 255.2 | 7.2 | 236 (226 to 289) | 29.5 | 3.98 | 4.00 | 1,153 | 0% to 15% |
| 32 | 32 | 843.1 | 23.8 | 633 (613 to 656) | 32.5 | 4.77 | 5.08 | 355 | 67% to 85% |
| 128 | 116 | 1,795.5 | 50.7 | 1,172 (1,169 to 1,687) | 60.2 | 8.98 | 12.18 | 164 | 100% |

No shared prefix, cache off: every request has 256 unique prompt tokens and 128 output tokens. Median of 3 runs; range = lowest to highest run.
x concurrency 1 = output tokens/s divided by the value at concurrency 1. Running = the server's own gauge, sampled while requests were running.
Joined a running batch: of the requests sent after the first C, those that received their first token while a request that was already generating when they were sent was still generating. A server that runs each batch to completion before it starts the next would show 0%. `-`: one request at a time.
<!-- END GENERATED: batching_scaling -->

- **Throughput.** 35.4 tokens/s with one request at a time, 1,795.5 tokens/s
  with 128 in flight: 50.7 times the output from the same GPU. The gain per
  added request shrinks: 7.2 times at concurrency 8, 23.8 times at 32.
- **Price.** Median time per output token goes from 28.0 to 60.2 ms (2.2
  times) and median end-to-end latency from 3.61 to 8.98 s (2.5 times). Up to
  concurrency 32 the time per token rises by 16% only (28.0 to 32.5 ms).
- **GPU readings.** Utilisation is 99 to 100% and power 294 to 299 W at every
  concurrency, also with a single request. The energy the GPU used per 1,000
  output tokens falls from 8,404 J to 164 J.
- **Requests join a running batch.** At concurrency 128, every later request
  of every run received its first token while requests that were already
  generating when it was sent kept generating. Its median time to first token
  was 1.2 s; a whole request took 9.0 s. A server that finishes one batch
  before it starts the next cannot do that.
- **At low concurrency this workload cannot show it.** All requests have the
  same length and the first C are sent together. At concurrency 8 they move in
  groups that start and finish almost together, so there is rarely a running
  batch to join (0 to 15% of the later requests). That is a property of the
  workload, not of the server.

What this is not: a comparison with a server that batches in another way. One
server with one scheduler was measured. The concurrency-1 row is the reference
without batching. The measure "joined a running batch" was defined after the
runs (section 8). The cache-on runs of this row give the same throughput
within 0.1% (section 2).

## 5. Reliability

<!-- BEGIN GENERATED: main_reliability -->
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
<!-- END GENERATED: main_reliability -->

![Pair ratios](report/figures/fig08_pair_ratios.png)

- Throughput repeats well: the median spread over the 3 rounds is 0.12%.
- Latency percentiles repeat less well, TTFT least: up to 44% for the median
  and 38% for p99. A TTFT number from a single run of this kind should not be
  trusted to better than that.
- The order inside a pair and the round had no visible effect on the ratio.
- With 3 rounds no confidence interval is given. The tables show the range.

The two diagnostics below have the same checks in
[report/tables](report/tables): all 48 runs valid at the first attempt.

## 6. Diagnostics

Each diagnostic is its own experiment with its own folder. None of its runs is
pooled with the main matrix.

### 6.1 Block boundary

vLLM caches whole blocks of 16 tokens. Four prefix lengths around a block
boundary, at concurrency 32:

<!-- BEGIN GENERATED: block_boundary -->
| Prefix tokens | Prompt tokens | Whole blocks in the prefix, tokens | Cached tokens per request, measured | Cache off tok/s | Cache on tok/s | Ratio on / off |
|---|---|---|---|---|---|---|
| 2047 | 2303 | 2032 | 2,032.0 | 273.6 | 758.1 | 2.7703 (0.11%) |
| 2048 | 2304 | 2048 | 2,048.0 | 273.4 | 767.0 | 2.8038 (0.51%) |
| 2049 | 2305 | 2048 | 2,048.0 | 273.1 | 763.1 | 2.7943 (0.10%) |
| 2064 | 2320 | 2064 | 2,064.0 | 271.5 | 763.8 | 2.8135 (0.32%) |

Concurrency 32. Cell: geometric mean of the pair ratios (spread of the pairs, max - min, relative to the mean).
<!-- END GENERATED: block_boundary -->

![Block boundary](report/figures/fig09_block_boundary.png)

- The reused tokens per request are exactly the whole blocks of the prefix:
  2,032 for a prefix of 2,047 tokens, 2,048 for 2,048 and for 2,049.
- A prefix one token short of the boundary gives a ratio 1.2% below the one at
  the boundary (2.7703 against 2.8038).
- The other differences are below 1% and are not interpreted (rule 4).

For an application this means: a shared prefix is reused in steps of 16
tokens, and the last, incomplete block is computed again for every request.

### 6.2 KV-cache memory

Prefix 2,048 and 4,096 at concurrency 128, with `--gpu-memory-utilization` 0.9
and 0.5 inside the same randomized rounds. At 0.5 the KV cache holds 127,216
tokens instead of 459,936.

<!-- BEGIN GENERATED: memory_pressure -->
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
<!-- END GENERATED: memory_pressure -->

![KV-cache memory](report/figures/fig10_memory_pressure.png)

- **Cache on: nothing changed.** Throughput and median TTFT differ by less
  than 1% between 0.9 and 0.5, time per output token by at most 1.4%, and the
  same number of requests ran at once. The KV cache was at most 41% full, with
  no preemption.
- **Cache off: the KV cache was full** (98 to 100%). Fewer requests ran at
  once (109 -> 51 and 59 -> 28) and more waited (17 -> 75 and 67 -> 99). At
  prefix 2,048 the server preempted requests 54 times in 3 runs. Median TTFT
  rose from 10.9 s to 35.5 s and from 68.4 s to 86.2 s.
- **Cache-off throughput went up, not down**: 252.9 -> 271.0 tokens/s (+7.2%)
  and 132.8 -> 148.7 (+12.0%), with time per output token falling from 437 to
  186 ms and from 446 to 179 ms. The main matrix shows the same direction: at
  these prefix lengths the cache-off server is faster at concurrency 32 than
  at 128. A smaller KV cache limits how many requests run at once.
- **So the ratio fell** (5.58 -> 5.23 and 8.65 -> 7.74) because the cache-off
  server changed, not because the cache-on server got slower.

What this run does not show: what happens when cached prefixes have to be
evicted. All requests share one prefix, it is stored once, and the cache-on
server never came close to filling the cache. Testing eviction needs many
different prefixes.

### 6.3 Output reproducibility

Not a performance measurement. 8 server starts (concurrency 1 and 16, cache
off and on, 2 fresh servers each); every server answers 24 random-token
prompts and 12 English prompts twice, with greedy decoding and 128 output
tokens. The comparison and its reading rule were fixed before the run
([PROTOCOL.md](PROTOCOL.md)).

<!-- BEGIN GENERATED: output_repro -->
| Comparison | What differs | c=1, random-token | c=1, English | c=16, random-token | c=16, English |
|---|---|---|---|---|---|
| Cache off, two fresh servers | baseline | 24 of 24 | 12 of 12 | 23 of 24 | 12 of 12 |
| Cache on, two fresh servers | baseline | 24 of 24 | 12 of 12 | 20 of 24 | 7 of 12 |
| Cache off, same server asked twice | baseline | 24 of 24 | 12 of 12 | 24 of 24 | 12 of 12 |
| Cache on, same server asked twice | prefix reused vs whole prompt reused | 22 of 24 | 9 of 12 | 20 of 24 | 4 of 12 |
| Cache off vs on, prefix reused | cache | 24 of 24 | 4 of 12 | 23 of 24 | 3 of 12 |
| Cache off vs on, whole prompt reused | cache | 22 of 24 | 4 of 12 | 20 of 24 | 5 of 12 |
| Cache off, concurrency 1 vs 16 | batching | 22 of 24 | 5 of 12 |  |  |
| Cache on, concurrency 1 vs 16 | batching | 22 of 24 | 4 of 12 |  |  |

Cell: outputs with identical token ids, of the prompts compared. For the last rows the two columns are random-token and English prompts.
<!-- END GENERATED: output_repro -->

Reading by the rule: the three baseline rows change nothing that the
experiment controls. The cache is named as a cause only where all three are
fully identical and a cache row is not.

- **Concurrency 1: the cache changes outputs.** The baseline is identical for
  all 36 prompts. Cache off against cache on differs for 8 of 12 English
  prompts. For the random-token prompts it differs for 0 of 24 when only the
  prefix is reused, and for 2 of 24 when the whole prompt is reused.
- **Concurrency 16: not separable.** The baseline itself differs (two fresh
  cache-on servers: 4 of 24 and 5 of 12 prompts differ), so this comparison
  cannot separate the cache from batching.
- **Concurrency changes outputs too**, with the cache off as well: 2 of 24 and
  7 of 12 prompts differ between concurrency 1 and 16.

<!-- BEGIN GENERATED: output_divergence -->
| Quantity | Value |
|---|---|
| Comparisons (rows x prompt families) | 28 |
| Differing outputs in all comparisons together | 85 |
| Largest gap between the two best tokens at a first divergence | 0.3750 |
| First divergences at an exact tie (gap 0) | 36 of 85 |
| First divergences where the other side chose the second-best token | 74 of 85 |
| First divergences at or before the first end-of-text token | 44 of 85 |
| Median gap over all positions, lowest to highest comparison | 6.125 to 7.125 |
| Generated positions with a gap of 0.3750 or less, all server starts | 3,337 of 73,728 (4.5%) |
| Generated positions with an exact tie, all server starts | 397 of 73,728 |

Gaps are differences of log-probabilities (natural log).
<!-- END GENERATED: output_divergence -->

![Gap between the two most likely tokens](report/figures/fig11_output_gaps.png)

Every one of the 85 differing outputs first differs at a position where the
two most likely tokens are nearly tied: a log-probability gap of 0.375 or
less, 36 of them an exact tie, where the median gap over all positions is
above 6. In 74 of 85 cases the other side chose the second-best token. The
server computes in bfloat16, and the gaps it reports are multiples of 1/32 in
this range. This is what rounding differences between two ways of computing
the same prompt would look like. It is an observation, not a proof of the
cause.

<!-- BEGIN GENERATED: output_within_answer -->
| Comparison | c=1, random-token | c=1, English | c=16, random-token | c=16, English |
|---|---|---|---|---|
| Cache off, two fresh servers | - | - | 1 of 1 | - |
| Cache on, two fresh servers | - | - | 4 of 4 | 3 of 5 |
| Cache off, same server asked twice | - | - | - | - |
| Cache on, same server asked twice | 2 of 2 | 1 of 3 | 4 of 4 | 2 of 8 |
| Cache off vs on, prefix reused | - | 2 of 8 | 1 of 1 | 4 of 9 |
| Cache off vs on, whole prompt reused | 2 of 2 | 2 of 8 | 4 of 4 | 3 of 7 |

Cell: of the differing outputs, those whose first difference is at or before the first end-of-text token. A client that stops at that token sees only these. `-`: no output differs.
<!-- END GENERATED: output_within_answer -->

With `--ignore-eos` the model keeps generating after its end-of-text token.
Of the 8 English outputs that differ at concurrency 1 between cache off and
cache on, 2 differ before that token. A client that stops there would see 2
of 12 answers change. In the one case read by hand the two answers say the
same thing in different words.

Not explained: why reusing the prefix changed the English outputs but none of
the random-token ones. One difference between the two prompt families that
could matter, and was not tested: a 2,304-token random prompt is longer than
the 2,048 tokens the server processes per step, so even with the cache off it
is computed in two steps that split at token 2,048, the same place where the
cached prefix ends. The English prompts have about 325 tokens and are computed
in one step with the cache off.

Consequence for testing: an exact-match test of model output must fix the
cache state and the concurrency, or compare with a tolerance.

## 7. What these results do not show

1. **Other hardware, models or versions.** One A40, one 7B model, vLLM 0.33.0,
   one session on one physical GPU.
2. **Real prompts.** Prompts are random token ids with one shared prefix per
   run, fixed lengths and a fixed output length. A real workload has many
   prefixes, different lengths and a hit rate that depends on traffic.
3. **Open-loop traffic.** The load keeps a fixed number of requests in flight
   and starts with a burst. There is no arrival rate, so nothing here says at
   which request rate a latency target is met. With one fixed output length,
   requests also stay in step at low concurrency (4.1).
4. **A cold cache.** The warm-up fills the cache. The cost of the first
   request with a new prefix is not measured.
5. **Eviction.** See 6.2.
6. **Statistical confidence.** Three rounds per condition. Ranges are shown;
   intervals are not.
7. **Answer quality.** Section 6.3 counts identical outputs. It does not
   judge them.
8. **Causes.** Section 4 and 6.3 say what the counters and the outputs show.
   The explanations offered there are marked as interpretations.
9. **Energy of the machine.** The power reading is the GPU board only, sampled
   every 2 seconds.

## 8. Corrections and deviations

- **GPU utilisation.** A note written after the pilot said that the cache-on
  server was "not limited by the GPU" because its average GPU utilisation was
  35 to 42%. That was wrong. The average included the start-up of the load
  generator, when the GPU was idle, and short runs were diluted more. The
  `*_mean` telemetry columns of `runs.csv` still have that definition (it is
  now written in PROTOCOL.md); this report computes load from the raw samples
  instead. No measurement code was changed. See [NOTES.md](NOTES.md).
- **Memory diagnostic: 24 runs instead of 12.** The plan took the 0.9 arm from
  the main matrix. It was measured again inside the same rounds as the 0.5
  arm, so the comparison never crosses experiments.
- **Pilot.** The 20 pilot runs are kept in `results_v3/pilot_b1` and are not
  in any table here.
- **Section 4.1 was added after the report.** It reads the no-prefix row of
  the main matrix again; no run was added. Its measure "joined a running
  batch" was defined after the data had been seen. It describes the runs and
  no reading rule depends on it.
- **Order of decisions.** The rule for adding rounds and for reading ratios was
  committed before the main matrix was frozen. The output diagnostic and its
  reading rule were written after the main matrix and before the diagnostic
  ran. The clarification of the telemetry columns was written after the main
  matrix.

## 9. Provenance and how to check

<!-- BEGIN GENERATED: provenance -->
| Folder | Runs | Manifest hash | Source commit | Frozen at (UTC) |
|---|---|---|---|---|
| `results_v3/main_b1` | 120 | `39fab210bbba` | `88bf99e` | 2026-11-13T10:26:45+00:00 |
| `results_v3/block_boundary_b1` | 24 | `250c402296fa` | `961fb1f` | 2026-11-14T11:53:07+00:00 |
| `results_v3/memory_pressure_b1` | 24 | `ecdab610b681` | `ff0055e` | 2026-11-14T13:39:22+00:00 |
| `results_v3/output_repro_b1` | 8 server starts | (not a frozen experiment) | `a69af55` |  |
<!-- END GENERATED: provenance -->

Every run folder holds its config, the server's start-up record and log, the
raw `/metrics` snapshots, one record per request, the telemetry samples and a
hash of all its files. The environment (package list, GPU, driver) is in
`environment.json` of each experiment. [report/provenance.json](report/provenance.json)
lists the hashes of the tables this report was made from.

No GPU is needed for any of this:

    pip install -r requirements-dev.txt
    python v3/bench.py verify results_v3/main_b1      # every run still passes validation
    python v3/bench.py analyze results_v3/main_b1     # rebuild runs.csv, pairs.csv, summary.csv
    python v3/bench.py report --check                 # the tables in this report match the data
    python v3/bench.py report                         # rewrite tables and figures

`analyze` gives byte-identical tables and writes a new time stamp into
`audit.json`. To measure again, see [README.md](README.md).

## 10. Earlier versions

The v1 runs (`results/`) and the v2 runs (`results_v2/`) and their report
(`analysis/REPORT.md`) are kept unchanged. They were measured with other
harnesses under other rules. No number in this report comes from them, and
they are not pooled with v3.

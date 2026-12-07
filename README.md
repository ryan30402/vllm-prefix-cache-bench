# vLLM Prefix Caching Benchmark

![tests](https://github.com/ryan30402/vllm-prefix-cache-bench/actions/workflows/tests.yml/badge.svg)

How much does vLLM prefix caching change throughput and latency, for which
prefix lengths and concurrency levels, and how far can the numbers be trusted?
The same server is measured with the cache off and on, back to back, under a
protocol that was written before the runs.

**Full report: [v3/REPORT.md](v3/REPORT.md).**

## Result

`Qwen/Qwen2.5-7B-Instruct` on one NVIDIA A40, vLLM 0.33.0. Each request has P
shared prefix tokens, 256 unique tokens and 128 output tokens. 168 runs with
84,000 measured requests, every run valid on the first attempt.

![Throughput ratio by prefix length and concurrency](v3/report/figures/fig01_speedup_grid.png)

Output tokens per second with the cache on, divided by the value with the
cache off:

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

- The gain grows with prefix length and concurrency: 2.80 times at prefix
  2,048 and concurrency 32 (273.0 -> 764.3 tokens/s), 8.67 times at prefix
  4,096 and concurrency 128 (132.7 -> 1,151.5 tokens/s).
- Without a shared prefix the cache has no measurable effect or cost.
- Decoding is not faster: at concurrency 1, time per output token is the same
  in both modes. The cache removes prompt computation, and under load that is
  what limits the cache-off server.
- The three repeats of a condition agree within 1.54% on the throughput
  ratio. TTFT varies much more between repeats and is reported with its range.
- With one shared prefix, cutting the KV-cache memory to 0.5 did not slow the
  cache-on server. Eviction of cached prefixes was not tested.
- The cache can change greedy outputs: at concurrency 1, 8 of 12 English
  prompts gave a different output with the cache on, each time starting at a
  position where two tokens were almost tied.

## Benchmark sweep

Closed loop with C requests in flight, C = 1 / 8 / 32 / 128, for five prefix
lengths. Every point is the median of 3 runs of 500 requests. Cache on is
blue, cache off is orange.

### Throughput by concurrency

![Output throughput by concurrency](v3/report/figures/fig02_throughput_by_concurrency.png)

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

With the cache off and a prefix of 2,048 or 4,096 tokens, throughput stops
growing early and is lower at concurrency 128 than at 32. With the cache on it
keeps rising up to concurrency 128 at every prefix length.

### Continuous batching: concurrency without a shared prefix

![Throughput and time per output token by concurrency](v3/report/figures/fig12_batching_scaling.png)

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

With nothing to reuse, this row shows batching alone. From 1 to 128 requests
in flight the same GPU gives 50.7 times the output tokens per second (35.4 ->
1,795.5), and the median time per output token rises 2.2 times (28.0 -> 60.2
ms). GPU utilisation reads 99 to 100% at every concurrency, so it does not say
how much work is done. At concurrency 128 every later request got its first
token while older requests were still generating, which a server that runs
each batch to completion cannot do. This is the no-prefix row of the main
matrix read again, not a comparison with another way of batching:
[report, section 4.1](v3/REPORT.md#41-continuous-batching-without-a-shared-prefix).

### Latency against throughput

![End-to-end latency against throughput](v3/report/figures/fig06_latency_vs_throughput.png)

Each line follows one server as concurrency rises from 1 to 128. Lower right
is better. With the cache off and a long prefix the line turns upward and then
back to the left: latency keeps growing while throughput falls.

### Time to first token

![Time to first token, p50 and p99](v3/report/figures/fig04_ttft.png)

Log scale. p99 over 500 requests is mostly the burst of the first C requests,
which a closed loop sends together; it is not a steady-state service p99.
Vertical bars show the range over the 3 runs: median TTFT differs by up to 44%
between runs of the same condition, so small TTFT differences are not
interpreted.

### Time per output token and end-to-end latency

![Time per output token and end-to-end latency](v3/report/figures/fig05_tpot_e2e.png)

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

All 20 conditions: [v3/report/tables/main_latency.md](v3/report/tables/main_latency.md).

### Prompt tokens computed per second

![Prompt tokens the server had to compute per second](v3/report/figures/fig07_prompt_tokens_computed.png)

Requests per second times the prompt tokens that were not served from the
cache. With the cache off this levels out near 4,500 to 5,000 once prompts are
long, so longer prompts mean fewer requests per second. With the cache on only
the 256 unique tokens per request are computed. That this level is a limit of
prompt computation fits the counters and the request rates; it was not
profiled. While requests were running, GPU utilisation was 97 to 100% in every
condition and both modes.

### More in the report

- [Ratio by prefix length](v3/REPORT.md#2-throughput), one line per concurrency level
- [Agreement of the three repeats](v3/REPORT.md#5-reliability) for all 20 conditions
- [Block boundary](v3/REPORT.md#61-block-boundary): prefix lengths around a 16-token block
- [KV-cache memory](v3/REPORT.md#62-kv-cache-memory): `--gpu-memory-utilization` 0.9 against 0.5
- [Output reproducibility](v3/REPORT.md#63-output-reproducibility): greedy outputs across servers, repeats, cache modes and concurrency

## Limits

One GPU model, one model, one vLLM version. Prompts are random token ids with
a single shared prefix and fixed lengths. The load is a closed loop with a
fixed number of requests in flight, not an arrival rate, so nothing here says
at which request rate a latency target is met. The cache is warm. Three
repeats per condition: ranges are shown, confidence intervals are not. The
full list is in [the report](v3/REPORT.md#7-what-these-results-do-not-show).

## How it is measured

- **One written contract.** [v3/PROTOCOL.md](v3/PROTOCOL.md) fixes the metric
  definitions, what makes a run invalid, and how results are read (for
  example: a ratio within 1% of 1.0 is reported as no measurable effect).
  The rules were committed before the main runs were frozen.
- **Frozen experiments.** An experiment is a manifest with every run, its
  order, the prompt-file hashes, the environment and a hash of the
  measurement code. It refuses to run if any of these changed.
- **Pairs.** Cache off and cache on are measured directly after each other,
  in random and balanced order, 3 times per condition.
- **Checked, not assumed.** Each run must show exactly the designed number of
  reused tokens, exactly 128 output tokens per request, no failed request and
  never more requests in flight than intended. A failed attempt is kept and
  the pair is repeated.
- **Traceable.** Every run keeps its raw records. The tables of the report
  and of this README are generated from them, and the tests fail if one of
  them differs from the data.

Check it without a GPU:

    pip install -r requirements-dev.txt
    pytest -q                                      # 198 tests
    python v3/bench.py verify results_v3/main_b1   # every run still passes validation
    python v3/bench.py report --check              # report tables match the data

How to run the measurements: [v3/README.md](v3/README.md). Lab notes, with
the mistakes made on the way: [v3/NOTES.md](v3/NOTES.md).

## Layout

| Path | Contents |
|---|---|
| `v3/REPORT.md` | the results |
| `v3/PROTOCOL.md` | the measurement contract |
| `v3/pcbench/`, `v3/bench.py` | the harness, the analyzer and the report tool |
| `v3/protocol/` | experiment specs |
| `v3/tests/` | CPU-only tests with stand-ins for `vllm` and `nvidia-smi` |
| `v3/report/` | generated tables, figures and provenance |
| `v3/NOTES.md` | lab notes |
| `results_v3/` | data: one folder per frozen experiment, one folder per run and attempt |

## Earlier versions

Two earlier rounds of this benchmark (v1 and v2) are kept in the repository
unchanged and are not part of the results above: code in `scripts/`,
`configs/`, `tests/`, `checks/` and `analysis/`, data in `results/` and
`results_v2/`, notes in `notes.md`. Their README is preserved as
[README_v1_v2.md](README_v1_v2.md).

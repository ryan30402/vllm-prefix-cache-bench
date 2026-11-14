# vLLM Prefix Caching Benchmark

![tests](https://github.com/ryan30402/vllm-prefix-cache-bench/actions/workflows/tests.yml/badge.svg)

How much does vLLM prefix caching change throughput and latency, for which
prefix lengths and concurrency levels, and how far can the numbers be trusted?
The same server is measured with the cache off and on, back to back, under a
protocol that was written before the runs.

## Result (v3)

`Qwen/Qwen2.5-7B-Instruct` on one NVIDIA A40, vLLM 0.33.0. Each request has P
shared prefix tokens, 256 unique tokens and 128 output tokens. 168 runs with
84,000 measured requests, every run valid on the first attempt.
**Full report: [v3/REPORT.md](v3/REPORT.md).**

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

Limits: one GPU model, one model, random-token prompts with a single shared
prefix, a closed loop with a fixed number of requests in flight, a warm cache.

## How v3 measures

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
  are generated from them, and the tests fail if a table in the report or in
  this README differs from the data.

Check it without a GPU:

    pip install -r requirements-dev.txt
    pytest -q                                      # 195 tests
    python v3/bench.py verify results_v3/main_b1   # every run still passes validation
    python v3/bench.py report --check              # report tables match the data

How to run the measurements: [v3/README.md](v3/README.md). Lab notes, with
the mistakes made on the way: [v3/NOTES.md](v3/NOTES.md).

## Earlier versions (v1 and v2)

v1 (150 runs) and v2 (42 runs) are kept unchanged: code in `scripts/`, data in
`results/` and `results_v2/`, report in `analysis/REPORT.md`. v3 was measured
again from scratch with a new harness and shares no data with them. Where the
text below differs from v3, v3 is the result to cite. The rest of this section
is the README as it stood before v3.

### Results (v1 and v2)

Qwen2.5-7B-Instruct on one NVIDIA A40, vLLM 0.33.0, 500 requests per run,
medians of 3 repeats. Full analysis: [analysis/REPORT.md](analysis/REPORT.md).

| Shared prefix / concurrency | Metric | Cache off | Cache on | Change |
|---|---|---|---|---|
| 2,048 tokens / 32 | Output throughput | 271 tok/s | 756 tok/s | 2.8x |
| 2,048 tokens / 32 | p50 end-to-end latency | 15.1 s | 5.3 s | −65% |
| 2,048 tokens / 32 | p50 TTFT | 1,276 ms | 634 ms | −50% |
| 4,096 tokens / 128 | Output throughput | 133 tok/s | 1,137 tok/s | 8.6x |
| 4,096 tokens / 128 | p50 TTFT | 68.4 s | 1.8 s | −97% |
| none / 32 | Output throughput | 832 tok/s | 832 tok/s | 1.00x |

These are the clean reference runs (42 runs, v2 harness). The figure shows the
earlier 20-condition sweep (150 runs, v1 harness), whose gains are up to 4%
higher because of a measurement flaw described in the report.

![Throughput gain from prefix caching, v1 sweep](analysis/figures/fig4_throughput_gain_heatmap.png)

What the data shows:

- The gain grows with prefix length and concurrency. Under load, prefill is
  the bottleneck, and the cache removes most of it.
- Decoding itself is not faster: TPOT is identical at concurrency 1. Under
  load TPOT still drops (105.9 → 36.9 ms at prefix 2048, concurrency 32)
  because other requests' prefill no longer delays decode steps.
- With `gpu_memory_utilization` lowered from 0.9 to 0.5, the cache-off server
  preempted requests at concurrency 128 and its median TTFT tripled. The
  cache-on server was unaffected: a shared prefix is stored once.
- Greedy outputs are reproducible within a cache state but differ between
  cache states, so exact-match tests must pin the cache state.

Known limitations (a synthetic single-prefix workload and closed-loop load
that starts with a burst) are documented in the report.

A review of the first harness (commit `1be108b`) found measurement and
reliability problems, including a warm-up overlap that made 10% of measured
requests full-prompt cache hits. The harness was rewritten and the main
conditions were measured again: the headline gain moved from 2.81x to 2.79x
and the zero-prefix control from 1.02x to 1.00x. Both data sets are kept and
reported side by side.

### How it works (v1 and v2 harness)

Each run starts a fresh server in its own process group, checks that the
server answering on the port is the one it started, sends warm-up requests,
reads the Prometheus counters, sends the measured requests with
`vllm bench serve`, and reads the counters again. The counter difference
therefore covers the measured requests only.

- **Prompts.** `make_workload.py` writes the prompt files: every prompt has an
  exact token count, all prompts share the same prefix tokens, and no measured
  prompt repeats a warm-up prompt.
- **Resume.** A run folder is named after a hash of its full config and
  environment, each retry is kept as a separate attempt, and a run is skipped
  only if its files and request counts check out.
- **Failures.** A missing metric, a counter that went down, a failed request
  or a server that died is an error. The sweep exits non-zero unless every run
  has a valid result.
- **Provenance.** Each run records the model revision, `pip freeze`, the
  server's start-up settings and the source commit, and the sweep refuses to
  start if the scripts differ from the last commit.

    pip install -r requirements.txt
    python scripts/make_workload.py configs/matrix_clean24.yaml
    python scripts/run_matrix.py configs/matrix_clean24.yaml
    python analysis/load_results_v2.py results_v2 analysis/runs_v2.csv
    python analysis/compare_v1_v2.py analysis/runs.csv analysis/runs_v2.csv

## Tests

Both harnesses are tested without a GPU against stand-ins for the `vllm`
command (`tests/fake_vllm.py`, `v3/tests/fake_vllm3.py`): process cleanup,
changed settings, damaged or missing files, missing metrics, failed requests,
interrupted runs and prompt generation.

    pip install -r requirements-dev.txt
    pytest -q

## Layout

| Path | Contents |
|---|---|
| `configs/` | sweep definitions |
| `scripts/` | generate prompts, start/stop server, run benchmark, scrape metrics, run a sweep |
| `tests/` | CPU-only tests and the fake `vllm` command |
| `checks/` | greedy-output comparison across cache states |
| `analysis/` | results loaders, plots, comparison, figures, report |
| `results/` | v1 sweep, one folder per run |
| `results_v2/` | clean reference runs, one folder per run and attempt |
| `workloads/` | manifests (checksums) of the generated prompt files |
| `notes.md` | lab notes, including bugs found along the way |
| `v3/` | v3 harness, protocol, specs, tests, report and lab notes (independent of the paths above) |
| `results_v3/` | v3 data: one folder per frozen experiment, one folder per run and attempt |

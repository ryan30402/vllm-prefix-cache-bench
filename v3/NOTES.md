# v3 lab notes

## 2026-11-12 Stage 0 to 2: audit, harness, protocol

Decision: re-measure everything as v3 instead of adding points to v2. Reason:
the report had two data sets made with two methods, and every sentence needed a
qualifier saying which one it came from.

Audit of v2 at `31bd3f2` (file evidence in v3/README.md):

- Confirmed in the code: run identity without measurement code
  (`scripts/common.py: config_hash`); resume checks only file presence and the
  `completed` count (`check_complete`); in-place writes; in
  `scripts/start_server.py` the write of `server.json` sits between `Popen` and
  the `try`, so a failed write leaks the server.
- Found while reading vLLM 0.33.0: `--generation-config` defaults to `auto`,
  so the server takes its default sampling settings from the model's
  `generation_config.json`, and `vllm bench serve` sends no temperature unless
  told to. v1 and v2 therefore did not decode greedily. As far as I know that
  file sets temperature 0.7, top_p 0.8, top_k 20 and repetition_penalty 1.05
  for this model; v2 kept no server logs, so this is not confirmed from our own
  data. The pilot's server log will show what the server reports. With
  `--ignore-eos` the output length was 128 either way.
- Found in the v2 data: `max_concurrent_requests` from `vllm bench serve` was
  64 at concurrency 32 and up to 172 at 128. Recomputed from start and end
  times, the peak was exactly 1, 32 and 128 in all 42 runs. The tool's number
  is not an in-flight count.
- Checked on the v2 data before making it a rule: duration recomputed from the
  per-request records differs from the tool's `duration` by at most 0.012%.

Design choices:

- `vllm bench serve` stays the load generator and the clock. Writing my own
  client would add a second thing to validate.
- The pair is the unit of work and of analysis.
- Hit counts are checked exactly. In v2 all 42 runs matched the block
  arithmetic exactly, so a mismatch in v3 means something changed.
- Memory pressure: the plan took the 0.9 arm from the main matrix (12 runs at
  0.5). I run both arms in the same rounds (24 runs). The v1 conclusion "cache
  on loses 1.5% under pressure" came from exactly such a cross-batch
  comparison and was wrong.
- The full package list is recorded per session but is not part of the run
  identity; vLLM, torch, transformers, Python and the GPU model are. A changed
  package list needs `--accept-new-host` and shows up in the audit.

Not done yet: any GPU run. Output-reproducibility diagnostic, figures and the
report follow once there is data. The rule for adding rounds will be written
here after the pilot and before `main` is frozen.

## 2026-11-12 Telemetry sampling changed before the first GPU run

First version: one long-lived `nvidia-smi -lms` process writing CSV to a file.
Problem found by reading my own code, not by a failure: whether that process
flushes each line when its output is a file is not something I can check
without a GPU, and it is stopped with SIGTERM. If it buffers, a short run ends
with an empty file and fails the "telemetry was recorded" rule for a reason
that has nothing to do with the measurement.

Now: the sampling thread runs one short `nvidia-smi` query per sample and
stamps it with the harness clock. No dependence on buffering or on the
timestamp format of the tool; the first sample is taken immediately. Cost: one
process start every 2 s, the same for cache on and off.

Also hardened: the summary numbers of `vllm bench serve` are stored for
reference; a non-finite value anywhere in them is now written as null instead
of breaking the JSON file.

## 2026-11-13 Smoke test and pilot on the A40

Smoke (4 runs) and pilot (20 runs) at commit `5f0c011`, one session, one GPU.
All 24 runs valid on the first attempt. I re-validated every attempt from the
pushed files and re-ran the analysis: `runs.csv`, `pairs.csv` and `summary.csv`
come out byte-identical.

Contract on real vLLM, pilot: 10,000 measured requests, 0 failed; every request
128 output tokens; server counters match the client exactly; hit tokens exact
in 20 of 20 runs (hit rate 0.8889 at prefix 2048, 0.9412 at 4096, 0.8850 at
2040, 0 at prefix 0 and with the cache off); 0 preemptions; peak in-flight
equals the configured concurrency. Prefix 2040 gave 2,032 reusable tokens per
request, which confirms 16-token blocks on this machine.

Pilot pair ratios (cache on / off, throughput), round 1 | round 2:

| Condition | Round 1 | Round 2 |
|---|---|---|
| prefix 0, concurrency 32 | 0.9986 | 1.0001 |
| prefix 2040, concurrency 32 | 2.7818 | 2.7785 |
| prefix 2048, concurrency 1 | 1.0748 | 1.0747 |
| prefix 2048, concurrency 128 | 5.6397 | 5.6257 |
| prefix 4096, concurrency 128 | 8.7079 | 8.7249 |

These are pilot numbers. They are not part of the main matrix and are not
pooled with it.

Run-to-run variation (same condition, same mode, round 1 vs round 2):
throughput at most 0.25%, median 0.04%; TPOT p50 at most 2.6%; TTFT p99 at most
6.6%; TTFT p50 at most 19% (prefix 2048, concurrency 128, cache on: 1,781 vs
1,471 ms, while throughput differed by 0.25%). So throughput is very stable and
TTFT p50 at high concurrency is not: in a closed loop the requests arrive in
waves and the median moves with the wave pattern. The rule for more rounds in
PROTOCOL.md was written from these numbers.

Three things the pilot showed that I did not expect:

- Outputs. With greedy decoding and identical prompts I compared the hash of
  each of the 500 outputs between runs. Concurrency 1: 500 of 500 identical,
  between rounds and between cache modes. Higher concurrency: not always
  identical even within one mode (prefix 0, concurrency 32, cache off, round 1
  vs round 2: 349 of 500), and about as different between modes (356 to 358).
  So a difference between cache on and off cannot be blamed on the cache by
  this comparison alone. The dedicated diagnostic (token ids, first diverging
  position, logprob margin) is still to do.
- GPU utilisation as reported by nvidia-smi: 76 to 86% with the cache off at
  concurrency 128, 35 to 42% with the cache on. The cache-on runs are not
  limited by the GPU there. Worth a look in the report, with the caveat that
  this number is the share of time any kernel was running, not a load measure.
- Time. The pilot took 5.3 h, not the 4 h I estimated. Per run about 385 s are
  not measurement: about 225 s until the server is ready and about 75 s of
  start-up for each of the two `vllm bench serve` passes (a 9 s warm-up pass
  took 85 s of wall time). In v2 the same overhead was about 90 s per run,
  estimated from its total run time. The
  difference I can see is that the virtual environment was moved to
  /workspace, a volume, and each process start imports thousands of files from
  it. Not verified yet; the main matrix will run from a virtual environment on
  the local disk with the same package versions, and the import time of both
  is measured first. This does not touch the measurement: the clock starts
  when a request is sent.

Estimate for the rest, with the method that reproduces the pilot (5.25 h
predicted, 5.28 h actual): main 35 h at 385 s overhead per run, 26 h at 110 s.

## 2026-11-14 Main matrix: 120 of 120 runs valid

Frozen 2026-11-13 at commit `88bf99e`, after the rule for more rounds was
committed. One session, one GPU (same UUID, driver and package-list hash as the
pilot). First run started 2026-11-13 10:27 UTC, last finished 2026-11-14 11:49
UTC: 25.4 h, against 26 h predicted. All 120 runs valid on the first attempt.
Re-validated from the pushed files; the re-run analysis gives byte-identical
`runs.csv`, `pairs.csv` and `summary.csv`.

Contract: 60,000 measured requests, 0 failed; 0 preemptions; hit tokens exact
in 120 of 120 runs (hit rate 0.5 / 0.8 / 0.8889 / 0.9412 at prefix 256 / 1024 /
2048 / 4096, 0 at prefix 0 and with the cache off); peak in-flight equals the
concurrency in every run; 30 of 60 pairs started with the cache on, 10 per
round.

Throughput ratio cache on / off, geometric mean of the three pairs:

| Prefix | c=1 | c=8 | c=32 | c=128 |
|---|---|---|---|---|
| 0 | 1.0002 | 1.0000 | 1.0008 | 0.9994 |
| 256 | 1.0097 | 1.0696 | 1.2237 | 1.5393 |
| 1024 | 1.0365 | 1.2678 | 1.9132 | 3.2780 |
| 2048 | 1.0751 | 1.5368 | 2.7999 | 5.6182 |
| 4096 | 1.1530 | 2.0826 | 4.7063 | 8.6699 |

Reading by the rules fixed before the run:

- Rule 4 (within 1% of 1.0 is "no measurable effect"): all four prefix-0 cells,
  and prefix 256 at concurrency 1 (1.0097). The last one is 0.03% below the
  line, and its three pairs agree to 0.03%, so the effect is probably real and
  just under the threshold I set. The rule stands; it is reported as "no
  measurable effect" with the number shown.
- Rule 3 (pairs spanning more than 2% is "unstable"): no cell. Largest span
  1.54% (prefix 4096, concurrency 128), all others at most 0.60%.
- Rule 1: no round added.

Variation over the three rounds (max - min, relative to the median, per
condition and mode): throughput median 0.12%, at most 1.51% (prefix 4096,
concurrency 128, cache on); TPOT p50 median 0.6%, at most 7.2%; TTFT p50 median
4.0%, at most 44% (prefix 0, concurrency 128, cache off); TTFT p99 at most 38%.
So rule 5 matters: a TTFT difference is only read against its range.

Order: pairs that started with the cache off and pairs that started with it on
give the same ratio (1.0003 vs 0.9997 relative to their condition's mean).
Mean ratio per round relative to the condition: 1.0006, 0.9997, 0.9997. No
drift that the design would need to correct.

Pilot vs main on the 8 numbers both measured (4 conditions x 2 modes): within
0.43%. They are not pooled; this only shows that moving the virtual environment
did not move the measurement.

Virtual environment: confirmed. Importing vllm took 35.2 s from the copy on
/workspace and 4.7 s from the copy on the local disk (`~/venv-lab`, built from
the `pip freeze` of the first one; the package-list hash is the same). The
main matrix spent 152 s per run on average outside the measured window (median
116 s, warm-up included), the pilot 385 s.

## 2026-11-14 Correction: the GPU utilisation numbers in the pilot note

The pilot note above says GPU utilisation was 76 to 86% with the cache off and
35 to 42% with the cache on at concurrency 128, and that the cache-on runs
"are not limited by the GPU there". That reading was wrong.

`gpu_utilization_pct_mean` averages the samples between the start and the exit
of the load generator process. In the pilot that process needed about 75 s to
start before it sent its first request, and the GPU was idle for that time. At
prefix 2048 and concurrency 128 a cache-on run lasts 45 s and a cache-off run
253 s, so the same idle time pulled the cache-on average down much further.

Check on the main matrix: in the raw samples, restricted to those at which the
server reported at least one running request, utilisation is 98 to 100% and
power 294 to 299 W in all 20 conditions and both modes (means over the three
rounds). The window average of the same runs is 73 to 99%, lowest for the
shortest runs.

So: while requests are running the GPU is busy in both modes, and the column
in `runs.csv` does not show it. Nothing was measured wrongly and no code is
changed (the frozen experiments still running use this code); the definition
is now written in PROTOCOL.md, and the report will compute load from the raw
samples. Lesson for me: I explained a number before checking what its window
was.

## 2026-11-14 Output diagnostic: design

Reason: the pilot showed different greedy outputs between two runs of the same
mode at concurrency 32. Comparing only cache off with cache on cannot say what
the cache does to outputs.

Design decisions, written to PROTOCOL.md before the first run:

- Same-mode comparisons (two fresh servers; same server asked twice) are the
  baseline. The cache is only named as a cause where the baseline is fully
  identical and off-vs-on is not.
- Token ids and the top-5 log-probabilities are requested from the server
  (`logprobs`, `return_tokens_as_token_ids`), so the first diverging position
  and the gap between the two best tokens there are data, not guesses.
- One primer prompt per prompt family is sent before the first pass. Without
  it the first prompt of a cache-on pass would find nothing to reuse and the
  label "prefix reused" would be false for it.
- Each pass checks the server counters: request count and prompt tokens exact,
  0 reused tokens with the cache off, at least the shared prefix of every
  random-token prompt with it on, and more in the second pass than the first.
- Random-token prompts are what the main matrix measured; 12 English prompts
  with a shared preamble are added because random tokens may give unusually
  flat or unusually peaked next-token distributions. I do not know which.
- `ignore_eos` keeps all outputs at 128 tokens. Divergences after the first
  end-of-text token are counted separately.
- The tool is not part of the measurement-code hash and writes to its own
  folder. Tested against the fake server, including one that changes its
  answer on purpose. Not run on the GPU yet.

## 2026-11-14 Diagnostics and output check: all valid

Block boundary (frozen 11:53 UTC, 1.7 h) and memory pressure (frozen 13:39
UTC, 2.0 h): 24 runs each, all valid on the first attempt. Output check: 8
server starts, 18:22 to 18:52 UTC, all 8 valid. Same GPU, same environment
identity and same measurement-code hash as the main matrix. Re-validated from
the pushed files; the output comparison table rebuilds byte-identical.

Block boundary (concurrency 32): ratio 2.7703 / 2.8038 / 2.7943 / 2.8135 at
prefix 2047 / 2048 / 2049 / 2064. Reused tokens per request are exactly 2032 /
2048 / 2048 / 2064. Only 2047 against 2048 differs by more than 1% (1.2%), so
that is the only difference I read: one token short of the boundary loses the
block.

Memory pressure (concurrency 128). What I expected: with less KV memory the
cache gets less useful. What happened: the cache-on server did not notice
(KV usage at most 0.41, same throughput, no preemption), and the cache-off
server got faster (252.9 -> 271.0 and 132.8 -> 148.7 tokens/s) while its
median TTFT tripled at prefix 2048 (10.9 s -> 35.5 s) and it preempted 54
times. So the ratio fell (5.58 -> 5.23, 8.65 -> 7.74) for a reason I had not
thought of: the baseline moved.

Why the cache-off server got faster: its KV cache was full, so fewer requests
ran at once (109 -> 51 and 59 -> 28, from the raw samples). The main matrix
already shows that this server is faster with fewer requests in flight at
these prefix lengths (273.0 at concurrency 32 against 252.6 at 128). I have
not profiled it, so this stays an explanation that fits, not a proven cause.

What the run does not test: eviction of cached prefixes. One shared prefix is
stored once. The name "memory pressure" fits the cache-off arm only. A real
eviction test needs many prefixes (stage 6).

Output check, read by the rule written before the run:

- Concurrency 1: all three baseline rows identical for all 36 prompts; cache
  off against cache on differs for 8 of 12 English prompts, 0 of 24
  random-token prompts with the prefix reused and 2 of 24 with the whole
  prompt reused. By rule 2 the cache is the cause here.
- Concurrency 16: two fresh cache-on servers already differ (20 of 24 and 7 of
  12 identical), so the cache cannot be separated from batching.
- All 85 differing outputs first differ at a gap of 0.375 or less between the
  two best tokens, 36 at an exact tie; 74 of 85 are a swap of the two best
  tokens. The server log says `dtype=torch.bfloat16`; the reported gaps are
  multiples of 1/32 in this range.
- 44 of 85 first differ at or before the first end-of-text token. For
  concurrency 1, cache off against on, English: 2 of 8.

This corrects the pilot note: "outputs are identical at concurrency 1" was
true for random-token prompts with a reused prefix only. I had generalised
from the one prompt family I had measured.

Open: why English prompts diverge with a reused prefix and random-token
prompts do not. A guess I have not tested: a 2,304-token prompt is already
computed in two steps that split at token 2,048 when the cache is off
(`--max-num-batched-tokens 2048`), which is where the cached prefix ends, so
both modes compute the suffix the same way; a 325-token prompt is computed in
one step with the cache off.

## 2026-11-14 Report

`python v3/bench.py report` builds every table of REPORT.md from
`results_v3/`, and `report --check` (run by the tests) fails if a table in the
report differs from the data. Reason: in v1 and v2 I copied numbers into the
README by hand, and a later re-run changed some of them without the text
following.

Decisions:

- `analyze.py` is not changed, so the committed analysis tables still rebuild
  byte-identical. Load while requests run is computed in `report.py` from the
  raw samples and written to `report/tables/load_by_run.csv`.
- The report says "prompt tokens computed per second" levels out near 4,500
  to 5,000 with the cache off. That number is arithmetic on measured request
  rates and the exact hit counters. That it is a limit of prompt computation
  is my reading; the report says so.
- GPU utilisation and power are 97 to 100% and 293 to 299 W in every cell,
  also at concurrency 1. They do not separate the conditions, so the report
  uses them only to say that the GPU was busy in both modes.
- Figures are not compared byte for byte in the tests (PNG bytes depend on
  the matplotlib build). Every number in a figure is in a table.

Not done (stage 6, optional): many prefixes with eviction, an open-loop
arrival rate with a latency target, other values of
`--max-num-batched-tokens`, more natural prompts.

## 2026-12-07 Batching section added to the report, no new run

Question I wanted the repository to answer in one place: what does batching
alone give on this server, before any cache? The main matrix already holds
that: the row without a shared prefix, concurrency 1 / 8 / 32 / 128, three
runs per mode. Section 4.1 of the report reads that row again. No GPU run was
added and no measurement code was changed; `report.py` and `figures.py` are
not measurement modules.

- Cache-off runs only, so no cache is involved. The cache-on runs of the same
  row agree within 0.1% on throughput.
- 35.4 -> 1,795.5 output tokens/s from concurrency 1 to 128 (50.7 times),
  time per output token 28.0 -> 60.2 ms.
- New measure, defined after seeing the data: a later request "joined a
  running batch" if it got its first token while a request that was already
  generating when it was sent was still generating. Cache off: 0 to 15% of the
  later requests at concurrency 8, 67 to 85% at 32, 100% at 128. With the
  cache on (nothing to reuse at this prefix): 1 to 63%, 79 to 87%, 100%.
- Why it is low at concurrency 8: the requests have one length and the first
  C are sent together, so they keep moving in groups. When a new request was
  sent in the cache-off runs, the requests still generating had a median of
  about 99% of their generation time behind them. The workload hides the
  effect there; the server is the same.

What I do not claim: that this compares continuous batching with static
batching. There is one server and one scheduler. The concurrency-1 row is the
reference without batching. A workload with mixed output lengths or an arrival
rate would show requests joining a batch at every concurrency (stage 6).

"""Tables and provenance for the v3 report.

Reads results_v3 and nothing else: the analysis tables of the three frozen
experiments, the raw telemetry samples of the runs in those tables, the
per-request records of the runs without a shared prefix, and the comparison
table of the output diagnostic. Every input folder must hold a v3
manifest that still matches its hash (or, for the output diagnostic, a v3
design), so v1 and v2 results cannot be read by mistake.

This module is not part of the measurement code. Figures are in figures.py.

Outputs, in v3/report/:
    tables/<name>.md      every table, as Markdown
    tables/load_by_run.csv  load of each run, recomputed from the raw samples
    provenance.json       what the tables were made from

REPORT.md and the README of the repository hold copies of tables between
`<!-- BEGIN GENERATED: name -->` and `<!-- END GENERATED: name -->`. Writing
the report refills those blocks and `check` compares them, so a number in such
a table cannot drift from the data.
"""

import csv
import io
import json
import re
from pathlib import Path

from . import ident, outputs
from .analyze import geomean, median
from .runner import load_manifest
from .schema import read_rows
from .store import RunError, atomic_write_text, read_json

EXPERIMENTS = {
    "main": "main_b1",
    "block_boundary": "block_boundary_b1",
    "memory_pressure": "memory_pressure_b1",
}
OUTPUT_DIR = "output_repro_b1"
NO_EFFECT = 0.01  # PROTOCOL.md, rule 4
UNSTABLE = 0.02  # PROTOCOL.md, rule 3
MODES = ("off", "on")
BLOCK = re.compile(
    r"(<!-- BEGIN GENERATED: (\w+) -->\n).*?(<!-- END GENERATED: \2 -->)", re.S
)


# ---------------------------------------------------------------- loading


def number(text: str):
    for kind in (int, float):
        try:
            return kind(text)
        except ValueError:
            pass
    return text


def read_table(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return [{k: number(v) for k, v in row.items()} for row in csv.DictReader(f)]


def busy_load(attempt: Path) -> dict:
    """Load of one run from its raw samples, while requests were running.

    A sample counts if it lies between the start and the exit of the load
    generator and the server reported at least one running request at that
    moment. GPU and server are sampled in the same loop iteration and carry the
    same time stamp. This leaves out the load generator's own start-up, which
    the `*_mean` telemetry columns of runs.csv include (PROTOCOL.md, Metrics).
    """
    marks = read_json(attempt / "telemetry.json")["marks"]
    lo, hi = marks["main_start"], marks["main_end"]
    busy = {}
    for row in read_table(attempt / "server_timeseries.csv"):
        running = row["num_requests_running"]
        if lo <= row["t"] <= hi and isinstance(running, (int, float)) and running >= 1:
            busy[row["t"]] = row
    gpu = [r for r in read_table(attempt / "gpu_telemetry.csv") if r["t"] in busy]
    if not busy or not gpu:
        raise RunError(f"{attempt}: no telemetry sample while requests were running")

    def mean(rows: list[dict], key: str) -> float:
        return sum(r[key] for r in rows) / len(rows)

    return {
        "window_s": hi - lo,
        "busy_samples": len(busy),
        "running_median": median([r["num_requests_running"] for r in busy.values()]),
        "waiting_median": median([r["num_requests_waiting"] for r in busy.values()]),
        "kv_cache_usage_busy_max": max(r["kv_cache_usage_perc"] for r in busy.values()),
        "gpu_utilization_pct_busy": mean(gpu, "utilization.gpu"),
        "gpu_power_w_busy": mean(gpu, "power.draw"),
    }


def load_experiment(exp_dir: Path) -> dict:
    manifest = load_manifest(exp_dir)
    audit = read_json(exp_dir / "analysis" / "audit.json")
    if audit["manifest_sha256"] != manifest["manifest_sha256"]:
        raise RunError(f"{exp_dir}: the analysis tables belong to another manifest")
    runs = read_table(exp_dir / "analysis" / "runs.csv")
    for run in runs:
        run.update(busy_load(exp_dir / run["source"]))
        prompt = run["prefix_len"] + manifest["spec"]["workload"]["suffix_len"]
        run["prompt_tokens_per_request"] = prompt
        run["computed_prompt_tok_per_s"] = (
            run["requests_per_s"] * prompt * (1 - run["cache_hit_rate"])
        )
        run["cached_tokens_per_request"] = prompt * run["cache_hit_rate"]
        run["gpu_j_per_1k_output_tok"] = (
            run["gpu_power_w_busy"] / run["output_tok_per_s"] * 1000
        )
    summary = read_table(exp_dir / "analysis" / "summary.csv")
    for row in summary:
        row["planned_pairs"] = manifest["spec"]["rounds"]
    return {
        "dir": exp_dir,
        "manifest": manifest,
        "audit": audit,
        "runs": runs,
        "pairs": read_table(exp_dir / "analysis" / "pairs.csv"),
        "summary": summary,
    }


def load_output(exp_dir: Path) -> dict:
    design = read_json(exp_dir / "design.json")
    if not str(design.get("protocol_version", "")).startswith("3."):
        raise RunError(f"{exp_dir} is not a v3 output diagnostic")
    arms = {
        a["arm"]: outputs.load_arm(exp_dir / "arms" / a["arm"])
        for a in outputs.arms(design)
    }
    bad = sorted(name for name, rows in arms.items() if rows is None)
    if bad:
        raise RunError(f"{exp_dir}: arms without valid outputs: {bad}")
    return {
        "dir": exp_dir,
        "design": design,
        "arms": arms,
        "comparison": read_table(exp_dir / "comparison.csv"),
        "details": read_json(exp_dir / "comparison_details.json"),
    }


def load(results_root: Path) -> dict:
    root = Path(results_root)
    data = {
        name: load_experiment(root / folder) for name, folder in EXPERIMENTS.items()
    }
    data["output_repro"] = load_output(root / OUTPUT_DIR)
    return data


# ---------------------------------------------------------------- helpers


def md(header: list[str], rows: list[list], notes: list[str] = ()) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    if notes:
        lines += [""] + list(notes)
    return "\n".join(lines) + "\n"


def num(x: float, digits: int = 1) -> str:
    return f"{x:,.{digits}f}"


def ms(x: float) -> str:
    return f"{x:,.0f}" if x >= 100 else f"{x:.1f}"


def with_range(row: dict, key: str, fmt=ms) -> str:
    return f"{fmt(row[key + '_median'])} ({fmt(row[key + '_min'])} to {fmt(row[key + '_max'])})"


def span(row: dict) -> float:
    """Spread of the pair ratios of a condition, relative to their geometric mean."""
    return (row["speedup_max"] - row["speedup_min"]) / row["speedup_geomean"]


def marks(row: dict) -> str:
    out = ""
    if abs(row["speedup_geomean"] - 1) <= NO_EFFECT:
        out += " *"
    if span(row) > UNSTABLE:
        out += " !"
    if row["pairs"] < row["planned_pairs"]:
        out += f" [{row['pairs']} of {row['planned_pairs']} pairs]"
    return out


def speedup_cell(row: dict) -> str:
    return f"{row['speedup_geomean']:.4f} ({span(row) * 100:.2f}%){marks(row)}"


SPEEDUP_NOTES = [
    "Cell: geometric mean of the pair ratios (spread of the pairs, max - min, "
    "relative to the mean).",
    f"`*` within {NO_EFFECT:.0%} of 1.0: reported as no measurable effect (rule 4). "
    f"`!` pairs spread over more than {UNSTABLE:.0%}: unstable (rule 3).",
]


def by_cell(runs: list[dict], *keys: str) -> dict[tuple, list[dict]]:
    out: dict[tuple, list[dict]] = {}
    for run in runs:
        out.setdefault(tuple(run[k] for k in keys), []).append(run)
    return out


def med(runs: list[dict], key: str) -> float:
    return median([r[key] for r in runs])


def spread(values: list[float]) -> float:
    return (max(values) - min(values)) / median(values)


# ---------------------------------------------------------------- main matrix


def main_speedup(exp: dict) -> str:
    cells = {(r["prefix_len"], r["concurrency"]): r for r in exp["summary"]}
    prefixes = sorted({p for p, _ in cells})
    concs = sorted({c for _, c in cells})
    rows = [
        [p]
        + [
            speedup_cell(cells[p, c]) if (p, c) in cells else "unmeasured"
            for c in concs
        ]
        for p in prefixes
    ]
    header = ["Prefix tokens"] + [f"Concurrency {c}" for c in concs]
    return md(header, rows, SPEEDUP_NOTES)


def main_throughput(exp: dict) -> str:
    cells = {(r["prefix_len"], r["concurrency"]): r for r in exp["summary"]}
    prefixes = sorted({p for p, _ in cells})
    concs = sorted({c for _, c in cells})
    rows = []
    for p in prefixes:
        row = [p]
        for c in concs:
            s = cells[p, c]
            off, on = s["output_tok_per_s_off_median"], s["output_tok_per_s_on_median"]
            row.append(f"{num(off)} -> {num(on)}")
        rows.append(row)
    header = ["Prefix tokens"] + [f"Concurrency {c}" for c in concs]
    notes = ["Cell: output tokens per second, cache off -> cache on, median of 3 runs."]
    return md(header, rows, notes)


LATENCY_HEADER = [
    "Prefix",
    "Conc.",
    "Cache",
    "TTFT p50 ms (range)",
    "Steady TTFT p50 ms",
    "TTFT p99 ms (range)",
    "TPOT p50 ms",
    "E2E p50 s",
    "E2E p99 s",
]
LATENCY_NOTES = [
    "Median over the 3 rounds of each run-level percentile; range = lowest to "
    "highest round. Steady = requests after the first C, which are sent together.",
]


def latency_rows(exp: dict, keep=lambda s: True) -> list[list]:
    rows = []
    for s in sorted(exp["summary"], key=lambda s: (s["prefix_len"], s["concurrency"])):
        if not keep(s):
            continue
        for mode in MODES:
            rows.append(
                [
                    s["prefix_len"],
                    s["concurrency"],
                    mode,
                    with_range(s, f"ttft_p50_ms_{mode}"),
                    ms(s[f"steady_ttft_p50_ms_{mode}_median"]),
                    with_range(s, f"ttft_p99_ms_{mode}"),
                    ms(s[f"tpot_p50_ms_{mode}_median"]),
                    num(s[f"e2e_p50_ms_{mode}_median"] / 1000, 2),
                    num(s[f"e2e_p99_ms_{mode}_median"] / 1000, 2),
                ]
            )
    return rows


def main_latency(exp: dict) -> str:
    return md(LATENCY_HEADER, latency_rows(exp), LATENCY_NOTES)


def main_latency_selected(exp: dict) -> str:
    def keep(s: dict) -> bool:
        return s["prefix_len"] in (0, 2048, 4096) and s["concurrency"] in (32, 128)

    return md(LATENCY_HEADER, latency_rows(exp, keep), LATENCY_NOTES)


LOAD_HEADER = [
    "Prefix",
    "Conc.",
    "Cache",
    "Requests/s",
    "Prompt tokens computed/s",
    "Running (median)",
    "Waiting (median)",
    "KV usage max",
    "GPU util. %",
    "GPU power W",
    "GPU J per 1k output tokens",
]
LOAD_NOTES = [
    "Median of 3 runs. Running, waiting, GPU utilisation and power use only the "
    "samples taken while the server reported at least one running request.",
    "Prompt tokens computed/s = requests/s x prompt length x (1 - cache hit rate). "
    "GPU J per 1k output tokens = GPU power / output tokens per second x 1000; "
    "board power of the GPU only, sampled every 2 s.",
]


def load_rows(exp: dict, keep=lambda key: True) -> list[list]:
    rows = []
    cells = by_cell(
        exp["runs"], "prefix_len", "concurrency", "gpu_memory_utilization", "cache"
    )
    for key in sorted(cells):
        if not keep(key):
            continue
        runs = cells[key]
        rows.append(
            [
                key[0],
                key[1],
                key[3],
                num(med(runs, "requests_per_s"), 2),
                num(med(runs, "computed_prompt_tok_per_s"), 0),
                num(med(runs, "running_median"), 0),
                num(med(runs, "waiting_median"), 0),
                num(max(r["kv_cache_usage_busy_max"] for r in runs), 2),
                num(med(runs, "gpu_utilization_pct_busy"), 0),
                num(med(runs, "gpu_power_w_busy"), 0),
                num(med(runs, "gpu_j_per_1k_output_tok"), 0),
            ]
        )
    return rows


def main_load(exp: dict) -> str:
    return md(LOAD_HEADER, load_rows(exp), LOAD_NOTES)


def main_load_selected(exp: dict) -> str:
    return md(LOAD_HEADER, load_rows(exp, lambda key: key[1] == 128), LOAD_NOTES)


def variation(exp: dict, key: str) -> tuple[float, float, tuple]:
    """Median and largest spread over the rounds, per condition and cache mode."""
    cells = by_cell(
        exp["runs"], "prefix_len", "concurrency", "gpu_memory_utilization", "cache"
    )
    spreads = {cell: spread([r[key] for r in runs]) for cell, runs in cells.items()}
    worst = max(spreads, key=spreads.get)
    return median(list(spreads.values())), spreads[worst], worst


def where(cell: tuple) -> str:
    return f"prefix {cell[0]}, concurrency {cell[1]}, cache {cell[3]}"


def relative_ratios(exp: dict) -> list[dict]:
    """Each pair ratio divided by the geometric mean of its condition."""
    means = {s["condition_id"]: s["speedup_geomean"] for s in exp["summary"]}
    return [
        {**p, "relative": p["output_tok_per_s_on_over_off"] / means[p["condition_id"]]}
        for p in exp["pairs"]
    ]


def reliability(exp: dict) -> str:
    audit, runs, pairs = exp["audit"], exp["runs"], exp["pairs"]
    attempts = sum(audit["attempts_by_state"].values())
    valid = audit["attempts_by_state"].get("VALIDATED", 0)
    rel = relative_ratios(exp)
    order = {
        first: geomean([p["relative"] for p in rel if p["first_in_pair"] == first])
        for first in MODES
    }
    rounds = sorted({p["round"] for p in rel})
    drift = [geomean([p["relative"] for p in rel if p["round"] == n]) for n in rounds]
    worst = max(exp["summary"], key=span)
    rows = [
        ["Runs in the tables / planned", f"{len(runs)} / {audit['planned']['runs']}"],
        ["Attempts made / valid", f"{attempts} / {valid}"],
        [
            "Pairs with a valid result / planned",
            f"{len(pairs)} / {audit['planned']['pairs']}",
        ],
        [
            "Measured requests / failed",
            f"{sum(r['requests'] for r in runs):,} / {sum(r['failed'] for r in runs)}",
        ],
        ["Preemptions", f"{sum(r['preemptions'] for r in runs):.0f}"],
        [
            "Runs whose cache-hit tokens equal the designed number exactly",
            f"{sum(r['hit_check'] == 'exact' for r in runs)} of {len(runs)}",
        ],
        [
            "Runs whose peak number of requests in flight equals the concurrency",
            f"{sum(r['peak_in_flight'] == r['concurrency'] for r in runs)} of {len(runs)}",
        ],
        [
            "Sessions / GPUs",
            f"{len({r['session_id'] for r in runs})} / {len({r['gpu_uuids'] for r in runs})}",
        ],
        [
            "Pairs that started with the cache on",
            f"{sum(p['first_in_pair'] == 'on' for p in pairs)} of {len(pairs)}",
        ],
        [
            "Largest spread of the pair ratios of one condition",
            f"{span(worst) * 100:.2f}% (prefix {worst['prefix_len']}, "
            f"concurrency {worst['concurrency']})",
        ],
    ]
    for label, key in (
        ("Throughput", "output_tok_per_s"),
        ("TPOT p50", "tpot_p50_ms"),
        ("TTFT p50", "ttft_p50_ms"),
        ("TTFT p99", "ttft_p99_ms"),
    ):
        mid, top, cell = variation(exp, key)
        rows.append(
            [
                f"{label}: spread over the 3 rounds, median / largest",
                f"{mid * 100:.2f}% / {top * 100:.2f}% ({where(cell)})",
            ]
        )
    rows += [
        [
            "Pair ratio relative to its condition, cache off first / cache on first",
            f"{order['off']:.4f} / {order['on']:.4f}",
        ],
        [
            "Pair ratio relative to its condition, by round",
            " / ".join(f"{d:.4f}" for d in drift),
        ],
    ]
    notes = [
        "Spread = (max - min) / median of the 3 runs of one condition and cache mode."
    ]
    return md(["Check", "Result"], rows, notes)


# ---------------------------------------------------------------- diagnostics


def block_boundary(exp: dict) -> str:
    runs = by_cell(exp["runs"], "prefix_len", "cache")
    block = exp["manifest"]["spec"]["workload"]["block_size"]
    rows = []
    for s in sorted(exp["summary"], key=lambda s: s["prefix_len"]):
        p = s["prefix_len"]
        on = runs[p, "on"]
        rows.append(
            [
                p,
                on[0]["prompt_tokens_per_request"],
                p - p % block,
                num(med(on, "cached_tokens_per_request"), 1),
                num(s["output_tok_per_s_off_median"]),
                num(s["output_tok_per_s_on_median"]),
                speedup_cell(s),
            ]
        )
    header = [
        "Prefix tokens",
        "Prompt tokens",
        "Whole blocks in the prefix, tokens",
        "Cached tokens per request, measured",
        "Cache off tok/s",
        "Cache on tok/s",
        "Ratio on / off",
    ]
    notes = [f"Concurrency {exp['summary'][0]['concurrency']}. " + SPEEDUP_NOTES[0]]
    return md(header, rows, notes)


def memory_pressure(exp: dict) -> str:
    runs = by_cell(exp["runs"], "prefix_len", "gpu_memory_utilization", "cache")
    summary = {
        (s["prefix_len"], s["gpu_memory_utilization"]): s for s in exp["summary"]
    }
    rows = []
    for p, g in sorted(summary, key=lambda key: (key[0], -key[1])):
        s = summary[p, g]
        for mode in MODES:
            cell = runs[p, g, mode]
            rows.append(
                [
                    p,
                    g,
                    f"{cell[0]['kv_cache_size_tokens']:,.0f}",
                    mode,
                    num(med(cell, "output_tok_per_s")),
                    speedup_cell(s) if mode == "on" else "",
                    num(med(cell, "running_median"), 0),
                    num(med(cell, "waiting_median"), 0),
                    num(max(r["kv_cache_usage_busy_max"] for r in cell), 2),
                    f"{sum(r['preemptions'] for r in cell):.0f}",
                    with_range(s, f"ttft_p50_ms_{mode}"),
                    ms(s[f"tpot_p50_ms_{mode}_median"]),
                ]
            )
    header = [
        "Prefix",
        "gpu_memory_utilization",
        "KV cache tokens",
        "Cache",
        "Output tok/s",
        "Ratio on / off",
        "Running (median)",
        "Waiting (median)",
        "KV usage max",
        "Preemptions (3 runs)",
        "TTFT p50 ms (range)",
        "TPOT p50 ms",
    ]
    notes = [
        f"Concurrency {exp['summary'][0]['concurrency']}. Running, waiting and KV "
        "usage: samples taken while the server reported at least one running request.",
        SPEEDUP_NOTES[0],
    ]
    return md(header, rows, notes)


OUTPUT_ROWS = [
    ("cache off, two fresh servers", "Cache off, two fresh servers", "baseline"),
    ("cache on, two fresh servers", "Cache on, two fresh servers", "baseline"),
    (
        "cache off, same server asked twice",
        "Cache off, same server asked twice",
        "baseline",
    ),
    (
        "cache on, same server asked twice (2nd time fully cached)",
        "Cache on, same server asked twice",
        "prefix reused vs whole prompt reused",
    ),
    ("cache off vs on (prefix reused)", "Cache off vs on, prefix reused", "cache"),
    (
        "cache off vs on (whole prompt reused)",
        "Cache off vs on, whole prompt reused",
        "cache",
    ),
]
FAMILIES = (("synthetic", "random-token"), ("natural", "English"))


def output_repro(out: dict) -> str:
    table = {(r["comparison"], r["family"]): r for r in out["comparison"]}
    concs = out["design"]["concurrency"]

    def cell(label: str, family: str) -> str:
        r = table[label, family]
        return f"{r['identical']} of {r['cases']}"

    header = ["Comparison", "What differs"] + [
        f"c={c}, {name}" for c in concs for _, name in FAMILIES
    ]
    rows = [
        [title, differs]
        + [cell(f"c{c}: {key}", fam) for c in concs for fam, _ in FAMILIES]
        for key, title, differs in OUTPUT_ROWS
    ]
    first = concs[0]
    for mode in MODES:
        for other in concs[1:]:
            label = f"cache {mode}: concurrency {first} vs {other}"
            rows.append(
                [f"Cache {mode}, concurrency {first} vs {other}", "batching"]
                + [cell(label, fam) for fam, _ in FAMILIES]
                + [""] * (len(FAMILIES) * (len(concs) - 1))
            )
    notes = [
        "Cell: outputs with identical token ids, of the prompts compared. For the "
        "last rows the two columns are random-token and English prompts.",
    ]
    return md(header, rows, notes)


def output_within_answer(out: dict) -> str:
    """Of the differing outputs, how many differ before the answer would end."""
    table = {(r["comparison"], r["family"]): r for r in out["comparison"]}
    concs = out["design"]["concurrency"]

    def cell(label: str, family: str) -> str:
        r = table[label, family]
        return (
            f"{r['different_within_answer']} of {r['different']}"
            if r["different"]
            else "-"
        )

    header = ["Comparison"] + [f"c={c}, {name}" for c in concs for _, name in FAMILIES]
    rows = [
        [title] + [cell(f"c{c}: {key}", fam) for c in concs for fam, _ in FAMILIES]
        for key, title, _ in OUTPUT_ROWS
    ]
    notes = [
        "Cell: of the differing outputs, those whose first difference is at or before "
        "the first end-of-text token. A client that stops at that token sees only these. "
        "`-`: no output differs.",
    ]
    return md(header, rows, notes)


def output_divergence(out: dict) -> str:
    details = [d for rows in out["details"].values() for d in rows]
    gaps_all = [r["median_gap_all_positions"] for r in out["comparison"]]
    positions = [
        g
        for arm in out["arms"].values()
        for row in arm.values()
        for g in row["top2_gap"]
    ]
    top = max(d["gap_at_divergence"] for d in details)
    near = sum(g <= top for g in positions)
    rows = [
        ["Comparisons (rows x prompt families)", len(out["comparison"])],
        ["Differing outputs in all comparisons together", len(details)],
        ["Largest gap between the two best tokens at a first divergence", f"{top:.4f}"],
        [
            "First divergences at an exact tie (gap 0)",
            f"{sum(d['gap_at_divergence'] == 0 for d in details)} of {len(details)}",
        ],
        [
            "First divergences where the other side chose the second-best token",
            f"{sum(d['other_took_runner_up'] for d in details)} of {len(details)}",
        ],
        [
            "First divergences at or before the first end-of-text token",
            f"{sum(d['within_answer'] for d in details)} of {len(details)}",
        ],
        [
            "Median gap over all positions, lowest to highest comparison",
            f"{min(gaps_all):.3f} to {max(gaps_all):.3f}",
        ],
        [
            f"Generated positions with a gap of {top:.4f} or less, all server starts",
            f"{near:,} of {len(positions):,} ({near / len(positions):.1%})",
        ],
        [
            "Generated positions with an exact tie, all server starts",
            f"{sum(g == 0 for g in positions):,} of {len(positions):,}",
        ],
    ]
    notes = ["Gaps are differences of log-probabilities (natural log)."]
    return md(["Quantity", "Value"], rows, notes)


# ---------------------------------------------------------------- batching


def joined_running_batch(rows: list[dict], concurrency: int) -> tuple[int, int]:
    """Of the later requests of a run, how many joined a running batch.

    A request joined a running batch if it received its first token while a
    request that was already generating when it was sent was still generating.
    A server that runs each batch to completion before it starts the next
    cannot produce such a request. The first `concurrency` requests are sent
    together and are not counted.
    """
    rows = sorted(rows, key=lambda r: r["start_s"])
    sent = [r["start_s"] for r in rows]
    first = [r["start_s"] + r["ttft_s"] for r in rows]
    end = [r["start_s"] + r["e2e_s"] for r in rows]
    later = range(concurrency, len(rows))
    joined = sum(
        any(first[j] <= sent[i] and end[j] > first[i] for j in range(len(rows)))
        for i in later
    )
    return joined, len(later)


def share_range(counts: list[tuple[int, int]]) -> str:
    """Lowest to highest share in whole percent, rounded down."""
    shares = sorted(100 * joined // total for joined, total in counts)
    if shares[0] == shares[-1]:
        return f"{shares[0]}%"
    return f"{shares[0]}% to {shares[-1]}%"


BATCHING_HEADER = [
    "Concurrency",
    "Running on the server (median)",
    "Output tokens/s",
    "x concurrency 1",
    "TTFT p50 ms (range)",
    "TPOT p50 ms",
    "E2E p50 s",
    "E2E p99 s",
    "GPU J per 1k output tokens",
    "Later requests that joined a running batch",
]
BATCHING_NOTES = [
    "No shared prefix, cache off: every request has 256 unique prompt tokens and "
    "128 output tokens. Median of 3 runs; range = lowest to highest run.",
    "x concurrency 1 = output tokens/s divided by the value at concurrency 1. "
    "Running = the server's own gauge, sampled while requests were running.",
    "Joined a running batch: of the requests sent after the first C, those that "
    "received their first token while a request that was already generating when "
    "they were sent was still generating. A server that runs each batch to "
    "completion before it starts the next would show 0%. `-`: one request at a time.",
]


def batching_scaling(exp: dict) -> str:
    """Throughput and latency by concurrency when nothing can be reused."""
    cells = {s["concurrency"]: s for s in exp["summary"] if s["prefix_len"] == 0}
    if 1 not in cells:
        raise RunError(f"{exp['dir']}: no run without a shared prefix at concurrency 1")
    plain = [r for r in exp["runs"] if r["prefix_len"] == 0 and r["cache"] == "off"]
    runs = by_cell(plain, "concurrency")
    base = cells[1]["output_tok_per_s_off_median"]
    rows = []
    for c in sorted(cells):
        s = cells[c]
        joined = [
            joined_running_batch(
                read_rows(exp["dir"] / r["source"] / "requests.jsonl"), c
            )
            for r in runs[c,]
        ]
        rows.append(
            [
                c,
                num(med(runs[c,], "running_median"), 0),
                num(s["output_tok_per_s_off_median"]),
                num(s["output_tok_per_s_off_median"] / base),
                with_range(s, "ttft_p50_ms_off"),
                ms(s["tpot_p50_ms_off_median"]),
                num(s["e2e_p50_ms_off_median"] / 1000, 2),
                num(s["e2e_p99_ms_off_median"] / 1000, 2),
                num(med(runs[c,], "gpu_j_per_1k_output_tok"), 0),
                "-" if c == 1 else share_range(joined),
            ]
        )
    return md(BATCHING_HEADER, rows, BATCHING_NOTES)


# ---------------------------------------------------------------- provenance


def provenance(data: dict, tables: dict[str, str]) -> dict:
    experiments = {}
    for name in EXPERIMENTS:
        exp = data[name]
        m = exp["manifest"]
        experiments[name] = {
            "folder": exp["dir"].name,
            "protocol_version": m["protocol_version"],
            "manifest_sha256": m["manifest_sha256"],
            "frozen_at": m["frozen_at"],
            "frozen_git_commit": exp["audit"]["frozen_git_commit"],
            "measurement_code_sha256": m["measurement_code"]["sha256"],
            "analysis_code_sha256": exp["audit"]["analysis_code_sha256"],
            "runs": len(exp["runs"]),
            "tables_sha256": {
                f: ident.sha256_file(exp["dir"] / "analysis" / f)
                for f in ("runs.csv", "pairs.csv", "summary.csv")
            },
        }
    out = data["output_repro"]
    experiments["output_repro"] = {
        "folder": out["dir"].name,
        "protocol_version": out["design"]["protocol_version"],
        "git_commit": out["design"]["git_commit"],
        "tool_code_sha256": out["design"]["tool_code_sha256"],
        "arms": len(out["arms"]),
        "tables_sha256": {
            "comparison.csv": ident.sha256_file(out["dir"] / "comparison.csv")
        },
    }
    return {
        "inputs": experiments,
        "report_code_sha256": ident.code_fingerprint(Path(__file__).read_text()),
        "tables_sha256": {
            k: ident.sha256_bytes(v.encode()) for k, v in sorted(tables.items())
        },
    }


def provenance_table(data: dict) -> str:
    rows = []
    for name in EXPERIMENTS:
        exp = data[name]
        m = exp["manifest"]
        rows.append(
            [
                f"`results_v3/{exp['dir'].name}`",
                len(exp["runs"]),
                f"`{m['manifest_sha256'][:12]}`",
                f"`{exp['audit']['frozen_git_commit'][:7]}`",
                m["frozen_at"],
            ]
        )
    out = data["output_repro"]
    rows.append(
        [
            f"`results_v3/{out['dir'].name}`",
            f"{len(out['arms'])} server starts",
            "(not a frozen experiment)",
            f"`{out['design']['git_commit'][:7]}`",
            "",
        ]
    )
    header = ["Folder", "Runs", "Manifest hash", "Source commit", "Frozen at (UTC)"]
    return md(header, rows)


# ---------------------------------------------------------------- output


def load_by_run_csv(data: dict) -> str:
    keys = [
        "experiment",
        "run_id",
        "prefix_len",
        "concurrency",
        "gpu_memory_utilization",
        "cache",
        "round",
        "duration_s",
        "window_s",
        "busy_samples",
        "running_median",
        "waiting_median",
        "kv_cache_usage_busy_max",
        "gpu_utilization_pct_busy",
        "gpu_power_w_busy",
        "gpu_utilization_pct_mean",
        "computed_prompt_tok_per_s",
        "gpu_j_per_1k_output_tok",
    ]
    buf = io.StringIO()
    writer = csv.DictWriter(
        buf, fieldnames=keys, lineterminator="\n", extrasaction="ignore"
    )
    writer.writeheader()
    for name in EXPERIMENTS:
        for run in data[name]["runs"]:
            row = {k: run[k] for k in keys}
            writer.writerow(
                {k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}
            )
    return buf.getvalue()


def build_tables(data: dict) -> dict[str, str]:
    main = data["main"]
    return {
        "main_speedup": main_speedup(main),
        "main_throughput": main_throughput(main),
        "main_latency": main_latency(main),
        "main_latency_selected": main_latency_selected(main),
        "main_load": main_load(main),
        "main_load_selected": main_load_selected(main),
        "main_reliability": reliability(main),
        "batching_scaling": batching_scaling(main),
        "block_boundary": block_boundary(data["block_boundary"]),
        "block_boundary_reliability": reliability(data["block_boundary"]),
        "memory_pressure": memory_pressure(data["memory_pressure"]),
        "memory_pressure_reliability": reliability(data["memory_pressure"]),
        "output_repro": output_repro(data["output_repro"]),
        "output_within_answer": output_within_answer(data["output_repro"]),
        "output_divergence": output_divergence(data["output_repro"]),
        "provenance": provenance_table(data),
    }


def sync_text(text: str, tables: dict[str, str]) -> str:
    """Replace every generated block of the report with the current table."""

    def fill(match: re.Match) -> str:
        name = match.group(2)
        if name not in tables:
            raise RunError(f"REPORT.md asks for an unknown table `{name}`")
        return match.group(1) + tables[name] + match.group(3)

    return BLOCK.sub(fill, text)


def files(data: dict) -> dict[str, str]:
    """Every file the report tool writes, by path relative to the output folder."""
    tables = build_tables(data)
    out = {f"tables/{name}.md": text for name, text in tables.items()}
    out["tables/load_by_run.csv"] = load_by_run_csv(data)
    out["provenance.json"] = json.dumps(provenance(data, tables), indent=2) + "\n"
    return out


def write(results_root: Path, out_dir: Path, report_paths: list[Path]) -> dict:
    data = load(results_root)
    tables = build_tables(data)
    for rel, text in files(data).items():
        (out_dir / rel).parent.mkdir(parents=True, exist_ok=True)
        atomic_write_text(out_dir / rel, text)
    for path in report_paths:
        atomic_write_text(path, sync_text(path.read_text(), tables))
    return data


def check(results_root: Path, out_dir: Path, report_paths: list[Path]) -> list[str]:
    """What differs between the data and the committed tables and documents."""
    data = load(results_root)
    tables = build_tables(data)
    problems = []
    for rel, text in files(data).items():
        path = out_dir / rel
        if not path.is_file() or path.read_text() != text:
            problems.append(f"{path} does not match the data")
    for path in report_paths:
        text = path.read_text()
        if sync_text(text, tables) != text:
            problems.append(f"a generated table in {path} does not match the data")
        if not BLOCK.search(text):
            problems.append(f"{path} has no generated table")
    return problems

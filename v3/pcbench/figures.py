"""Figures for the v3 report, drawn from the data that report.load() returns.

Needs matplotlib (in requirements-dev.txt); the tables in report.py do not.
Every figure has its numbers in a table of v3/report/tables/, so no value is
readable from a figure only.

Colours: cache on is always blue and cache off always orange. An ordered
quantity (prefix length, concurrency) is one hue from light to dark. The hex
values are a fixed, colour-blind-checked palette; see v3/report/README.md.
"""

from fractions import Fraction
from pathlib import Path

from .report import NO_EFFECT, by_cell, med, relative_ratios, span

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
GRAY = "#c3c2b7"
COLOR = {"on": "#2a78d6", "off": "#eb6834"}
LABEL = {"on": "cache on", "off": "cache off"}
RAMP4 = ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]
SEQUENTIAL = [
    "#cde2fb",
    "#9ec5f4",
    "#6da7ec",
    "#3987e5",
    "#256abf",
    "#184f95",
    "#0d366b",
]
SETUP = "Qwen2.5-7B-Instruct, one NVIDIA A40, vLLM 0.33.0"
DPI = 160


def pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "axes.edgecolor": AXIS,
            "axes.linewidth": 0.75,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.75,
            "grid.linestyle": "-",
            "axes.labelcolor": INK2,
            "axes.titlesize": 9,
            "axes.titlecolor": INK,
            "axes.titlelocation": "left",
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.labelcolor": INK2,
            "ytick.labelcolor": INK2,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "xtick.minor.size": 0,
            "ytick.minor.size": 0,
            "legend.frameon": False,
            "lines.linewidth": 1.5,
            "lines.markersize": 7,
            "lines.markeredgewidth": 1.5,
            "lines.markeredgecolor": SURFACE,
            "lines.solid_capstyle": "round",
            "lines.solid_joinstyle": "round",
        }
    )
    return plt


def heading(fig, title: str, subtitle: str, top: float = 0.98) -> None:
    fig.text(0.012, top, title, fontsize=11.5, fontweight="bold", color=INK, va="top")
    fig.text(0.012, top - 0.3 / fig.get_figheight(), subtitle, color=INK2, va="top")


def save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI)
    fig.clf()


def legend(fig, handles, y: float) -> None:
    fig.legend(
        handles=handles,
        loc="upper right",
        bbox_to_anchor=(0.995, y),
        ncol=len(handles),
        handlelength=1.6,
        columnspacing=1.4,
        labelcolor=INK2,
    )


def cells(exp: dict) -> dict[tuple, dict]:
    return {(s["prefix_len"], s["concurrency"]): s for s in exp["summary"]}


def axes_of(exp: dict) -> tuple[list[int], list[int]]:
    keys = cells(exp)
    return sorted({p for p, _ in keys}), sorted({c for _, c in keys})


def concurrency_axis(ax, concs: list[int]) -> None:
    ax.set_xscale("log", base=2)
    ax.set_xticks(concs, [str(c) for c in concs])
    ax.set_xlim(concs[0] / 1.6, concs[-1] * 1.6)
    ax.minorticks_off()
    ax.grid(axis="x", visible=False)


def plain_ticks(axis, values: list[float], unit: str = "") -> None:
    from matplotlib.ticker import NullLocator

    axis.set_ticks(values, [f"{v:,g}{unit}" for v in values])
    axis.set_minor_locator(NullLocator())


def small_multiples(plt, exp, height: float, rows: int = 1):
    prefixes, concs = axes_of(exp)
    fig, grid = plt.subplots(
        rows, len(prefixes), figsize=(10.5, height), sharey="row", squeeze=False
    )
    for ax, p in zip(grid[0], prefixes):
        ax.set_title(f"prefix {p:,} tokens" if p else "no shared prefix")
    for ax in grid[-1]:
        ax.set_xlabel("concurrency")
    for ax in grid.flat:
        concurrency_axis(ax, concs)
    return fig, grid, prefixes, concs


def mode_lines(
    ax, concs: list[int], series: dict[str, list[float]], ranges=None
) -> list:
    handles = []
    for mode in ("off", "on"):
        if ranges:
            lo, hi = ranges[mode]
            ax.vlines(concs, lo, hi, color=COLOR[mode], linewidth=1.5, alpha=0.45)
        handles += ax.plot(
            concs, series[mode], "-o", color=COLOR[mode], label=LABEL[mode]
        )
    return handles


# ---------------------------------------------------------------- main matrix


def speedup_grid(plt, data: dict, path: Path) -> None:
    from matplotlib.colors import LinearSegmentedColormap, LogNorm

    exp = data["main"]
    grid, (prefixes, concs) = cells(exp), axes_of(exp)
    cmap = LinearSegmentedColormap.from_list("blue", SEQUENTIAL)
    top = max(s["speedup_geomean"] for s in grid.values())
    norm = LogNorm(vmin=1.0, vmax=top)
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    fig.subplots_adjust(left=0.2, right=0.97, top=0.76, bottom=0.14)
    for i, p in enumerate(prefixes):
        for j, c in enumerate(concs):
            s = grid[p, c]
            value = s["speedup_geomean"]
            shade = cmap(norm(max(value, 1.0)))
            ax.add_patch(
                plt.Rectangle((j - 0.5, i - 0.5), 1, 1, color=shade, ec=SURFACE, lw=2.5)
            )
            dark = norm(max(value, 1.0)) > 0.45
            none = abs(value - 1) <= NO_EFFECT
            ax.text(
                j,
                i,
                f"{value:.2f}x" + ("*" if none else ""),
                ha="center",
                va="center",
                fontsize=10.5,
                color="#ffffff" if dark else INK,
            )
    ax.set_xlim(-0.5, len(concs) - 0.5)
    ax.set_ylim(len(prefixes) - 0.5, -0.5)
    ax.set_xticks(range(len(concs)), [str(c) for c in concs])
    ax.set_yticks(range(len(prefixes)), [f"{p:,}" for p in prefixes])
    ax.set_xlabel("concurrency (requests in flight)")
    ax.set_ylabel("shared prefix, tokens")
    ax.grid(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    heading(
        fig,
        "Output throughput with prefix caching, relative to cache off",
        f"Output tokens/s, cache on / cache off; geometric mean of 3 pairs.\n{SETUP}; "
        "256 unique + 128 output tokens per request.",
    )
    fig.text(
        0.012,
        0.02,
        "* within 1% of 1.0: reported as no measurable effect",
        color=INK2,
        fontsize=8,
    )
    save(fig, path)


def throughput_sweep(plt, data: dict, path: Path) -> None:
    exp = data["main"]
    fig, grid, prefixes, concs = small_multiples(plt, exp, 3.5)
    fig.subplots_adjust(left=0.07, right=0.985, top=0.68, bottom=0.14, wspace=0.12)
    table = cells(exp)
    for ax, p in zip(grid[0], prefixes):
        series = {
            m: [table[p, c][f"output_tok_per_s_{m}_median"] for c in concs]
            for m in ("off", "on")
        }
        handles = mode_lines(ax, concs, series)
        same = abs(series["on"][-1] - series["off"][-1]) < 120
        for mode in ("on",) if same else ("off", "on"):
            y = series[mode][-1]
            ax.annotate(
                f"{y:,.0f}",
                (concs[-1], y),
                textcoords="offset points",
                xytext=(0, 7),
                ha="center",
                color=INK2,
                fontsize=8,
            )
        ax.set_ylim(0, 2050)
    grid[0][0].set_ylabel("output tokens per second")
    plain_ticks(grid[0][0].yaxis, [0, 500, 1000, 1500, 2000])
    heading(
        fig,
        "Output throughput by concurrency",
        "Median of 3 runs; the spread over the runs is smaller than the markers. Without "
        f"a shared prefix the two lines coincide.\n{SETUP}.",
    )
    legend(fig, handles, 0.84)
    save(fig, path)


def speedup_by_prefix(plt, data: dict, path: Path) -> None:
    exp = data["main"]
    table, (prefixes, concs) = cells(exp), axes_of(exp)
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    fig.subplots_adjust(left=0.09, right=0.8, top=0.78, bottom=0.13)
    handles = []
    for color, c in zip(RAMP4, concs):
        ys = [table[p, c]["speedup_geomean"] for p in prefixes]
        handles += ax.plot(prefixes, ys, "-o", color=color, label=f"concurrency {c}")
        ax.annotate(
            f"concurrency {c}: {ys[-1]:.2f}x",
            (prefixes[-1], ys[-1]),
            textcoords="offset points",
            xytext=(9, -3),
            color=INK2,
            fontsize=8,
        )
    ax.axhline(1, color=AXIS, linewidth=0.75)
    ax.set_xticks(prefixes, [f"{p:,}" for p in prefixes])
    ax.set_xlim(-150, prefixes[-1] + 150)
    ax.set_ylim(0, 9.5)
    plain_ticks(ax.yaxis, [0, 1, 2, 4, 6, 8], "x")
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("shared prefix, tokens")
    ax.set_ylabel("output throughput, cache on / cache off")
    heading(
        fig,
        "The gain grows with prefix length and with concurrency",
        f"Geometric mean of 3 pair ratios per point. {SETUP}.",
    )
    ax.legend(handles=handles, loc="upper left", labelcolor=INK2, handlelength=1.6)
    save(fig, path)


def latency_grid(
    plt, data: dict, path: Path, rows: list[tuple], title: str, sub: str
) -> None:
    """One row of small multiples per metric: (key, label, scale, ticks, limits)."""
    exp = data["main"]
    fig, grid, prefixes, concs = small_multiples(
        plt, exp, 1.5 + 2.2 * len(rows), len(rows)
    )
    fig.subplots_adjust(
        left=0.075,
        right=0.985,
        top=1 - 1.05 / fig.get_figheight(),
        bottom=0.5 / fig.get_figheight(),
        wspace=0.12,
        hspace=0.22,
    )
    table = cells(exp)
    for line, (key, label, scale, ticks, limits) in zip(grid, rows):
        for ax, p in zip(line, prefixes):
            series, ranges = {}, {}
            for m in ("off", "on"):
                series[m] = [table[p, c][f"{key}_{m}_median"] / scale for c in concs]
                ranges[m] = (
                    [table[p, c][f"{key}_{m}_min"] / scale for c in concs],
                    [table[p, c][f"{key}_{m}_max"] / scale for c in concs],
                )
            handles = mode_lines(ax, concs, series, ranges)
            ax.set_yscale("log")
            ax.set_ylim(*limits)
        line[0].set_ylabel(label)
        plain_ticks(line[0].yaxis, ticks)
    heading(fig, title, sub)
    legend(fig, handles, 1 - 0.55 / fig.get_figheight())
    save(fig, path)


def ttft(plt, data: dict, path: Path) -> None:
    latency_grid(
        plt,
        data,
        path,
        [
            (
                "ttft_p50_ms",
                "TTFT p50, ms (log scale)",
                1,
                [100, 1000, 10000, 100000],
                (40, 180000),
            ),
            (
                "ttft_p99_ms",
                "TTFT p99, ms (log scale)",
                1,
                [100, 1000, 10000, 100000],
                (40, 180000),
            ),
        ],
        "Time to first token",
        "Median of 3 runs; vertical bars span the 3 runs. p99 is mostly the burst of the "
        f"first C requests,\nwhich a closed loop sends together. {SETUP}.",
    )


def tpot_e2e(plt, data: dict, path: Path) -> None:
    latency_grid(
        plt,
        data,
        path,
        [
            (
                "tpot_p50_ms",
                "time per output token p50, ms (log)",
                1,
                [30, 100, 300],
                (20, 650),
            ),
            (
                "e2e_p50_ms",
                "end-to-end latency p50, s (log)",
                1000,
                [3, 10, 30, 100],
                (2.4, 200),
            ),
        ],
        "Time per output token and end-to-end latency",
        f"Median of 3 runs; vertical bars span the 3 runs. {SETUP}.",
    )


def latency_vs_throughput(plt, data: dict, path: Path) -> None:
    exp = data["main"]
    table, (prefixes, concs) = cells(exp), axes_of(exp)
    fig, grid = plt.subplots(
        1, len(prefixes), figsize=(10.5, 3.7), sharey=True, sharex=True
    )
    fig.subplots_adjust(left=0.07, right=0.985, top=0.68, bottom=0.15, wspace=0.12)
    for ax, p in zip(grid, prefixes):
        ax.set_title(f"prefix {p:,} tokens" if p else "no shared prefix")
        handles = []
        for mode in ("off", "on"):
            xs = [table[p, c][f"output_tok_per_s_{mode}_median"] for c in concs]
            ys = [table[p, c][f"e2e_p50_ms_{mode}_median"] / 1000 for c in concs]
            handles += ax.plot(xs, ys, "-o", color=COLOR[mode], label=LABEL[mode])
            if mode == "off":
                for c, x, y in zip(concs, xs, ys):
                    ax.annotate(
                        f"c={c}",
                        (x, y),
                        textcoords="offset points",
                        xytext=(0, 8) if c == concs[0] else (-7, 5),
                        ha="center" if c == concs[0] else "right",
                        color=MUTED,
                        fontsize=7.5,
                    )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(20, 3000)
        ax.set_ylim(2.4, 210)
        plain_ticks(ax.xaxis, [30, 100, 300, 1000])
        ax.set_xlabel("output tokens per second")
    grid[0].set_ylabel("end-to-end latency p50, s (log)")
    plain_ticks(grid[0].yaxis, [3, 10, 30, 100])
    heading(
        fig,
        "Latency against throughput as concurrency rises from 1 to 128",
        "Each line connects concurrency 1, 8, 32 and 128 (labelled on the cache-off line). "
        f"Lower right is better.\nMedian of 3 runs. {SETUP}.",
    )
    legend(fig, handles, 0.84)
    save(fig, path)


def prefill_rate(plt, data: dict, path: Path) -> None:
    exp = data["main"]
    fig, grid, prefixes, concs = small_multiples(plt, exp, 3.5)
    fig.subplots_adjust(left=0.07, right=0.985, top=0.68, bottom=0.14, wspace=0.12)
    runs = by_cell(exp["runs"], "prefix_len", "concurrency", "cache")
    for ax, p in zip(grid[0], prefixes):
        series = {
            m: [med(runs[p, c, m], "computed_prompt_tok_per_s") for c in concs]
            for m in ("off", "on")
        }
        handles = mode_lines(ax, concs, series)
        ax.set_ylim(0, 5600)
    grid[0][0].set_ylabel("prompt tokens computed per second")
    plain_ticks(grid[0][0].yaxis, [0, 1000, 2000, 3000, 4000, 5000])
    heading(
        fig,
        "Prompt tokens the server had to compute per second",
        "Requests/s x prompt length x (1 - cache hit rate), median of 3 runs. With the "
        f"cache off this levels out\nnear 4,500 to 5,000 once prompts are long. {SETUP}.",
    )
    legend(fig, handles, 0.84)
    save(fig, path)


def pair_ratios(plt, data: dict, path: Path) -> None:
    exp = data["main"]
    rel = by_cell(relative_ratios(exp), "prefix_len", "concurrency")
    keys = sorted(rel)
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    fig.subplots_adjust(left=0.27, right=0.9, top=0.86, bottom=0.09)
    worst = max(exp["summary"], key=span)
    for i, key in enumerate(keys):
        xs = [(p["relative"] - 1) * 100 for p in rel[key]]
        ax.hlines(i, min(xs), max(xs), color=COLOR["on"], linewidth=1.5, alpha=0.45)
        ax.plot(xs, [i] * len(xs), "o", color=COLOR["on"])
        if key == (worst["prefix_len"], worst["concurrency"]):
            ax.annotate(
                f"largest spread: {span(worst) * 100:.2f}%",
                (max(xs), i),
                textcoords="offset points",
                xytext=(8, -3),
                color=INK2,
                fontsize=8,
            )
    ax.axvline(0, color=AXIS, linewidth=0.75)
    ax.set_yticks(
        range(len(keys)),
        [f"prefix {p:,} / concurrency {c}" for p, c in keys],
        fontsize=8,
    )
    ax.set_ylim(len(keys) - 0.4, -0.6)
    ax.set_xlim(-1.3, 1.9)
    plain_ticks(ax.xaxis, [-1, -0.5, 0, 0.5, 1], "%")
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("pair ratio relative to the mean of its condition")
    heading(
        fig,
        "The three pairs of every condition agree closely",
        "Each dot is one pair (cache off and cache on measured back to back). A condition "
        "counts as\nunstable above a spread of 2%; none is.",
    )
    save(fig, path)


# ---------------------------------------------------------------- diagnostics


def block_boundary(plt, data: dict, path: Path) -> None:
    exp = data["block_boundary"]
    pairs = by_cell(exp["pairs"], "prefix_len")
    on_runs = by_cell([r for r in exp["runs"] if r["cache"] == "on"], "prefix_len")
    summary = sorted(exp["summary"], key=lambda s: s["prefix_len"])
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    fig.subplots_adjust(left=0.12, right=0.97, top=0.76, bottom=0.2)
    for i, s in enumerate(summary):
        p = s["prefix_len"]
        ys = [x["output_tok_per_s_on_over_off"] for x in pairs[(p,)]]
        ax.plot([i] * len(ys), ys, "o", color="#86b6ef", markersize=6)
        ax.plot([i], [s["speedup_geomean"]], "D", color="#1c5cab", markersize=8)
        ax.annotate(
            f"{s['speedup_geomean']:.3f}x",
            (i, s["speedup_geomean"]),
            textcoords="offset points",
            xytext=(11, -3),
            color=INK2,
            fontsize=8.5,
        )
    labels = [
        f"{s['prefix_len']:,}\n{med(on_runs[(s['prefix_len'],)], 'cached_tokens_per_request'):,.0f} cached"
        for s in summary
    ]
    ax.set_xticks(range(len(summary)), labels)
    ax.set_xlim(-0.6, len(summary) - 0.3)
    ax.set_ylim(2.74, 2.84)
    ticks = [2.74, 2.76, 2.78, 2.80, 2.82, 2.84]
    ax.set_yticks(ticks, [f"{t:.2f}x" for t in ticks])
    ax.grid(axis="x", visible=False)
    ax.set_xlabel(
        "shared prefix, tokens (and tokens served from the cache per request)"
    )
    ax.set_ylabel("throughput, cache on / cache off")
    heading(
        fig,
        "One token short of a 16-token block loses the whole block",
        "Light dots: the 3 pairs. Dark diamond: their geometric mean. Concurrency 32.\n"
        "The axis does not start at zero: the whole range shown is 3.6%.",
    )
    save(fig, path)


def rounded_bar(plt, ax, x: float, height: float, width: float, color: str) -> None:
    """A column with a rounded top and a square foot on the baseline.

    Call after the axis limits are final: the corner radius is fixed in pixels.
    """
    from matplotlib.patches import PathPatch
    from matplotlib.path import Path as Outline

    box = ax.get_window_extent()
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    px_x, px_y = box.width / (x1 - x0), box.height / (y1 - y0)
    rx = min(6.5 / px_x, width / 2)  # 6.5 device pixels at 160 dpi
    ry = min(6.5 / px_y, height)
    left, right = x - width / 2, x + width / 2
    points = [
        (left, 0),
        (left, height - ry),
        (left, height),
        (left + rx, height),
        (right - rx, height),
        (right, height),
        (right, height - ry),
        (right, 0),
        (left, 0),
    ]
    codes = [
        Outline.MOVETO,
        Outline.LINETO,
        Outline.CURVE3,
        Outline.CURVE3,
        Outline.LINETO,
        Outline.CURVE3,
        Outline.CURVE3,
        Outline.LINETO,
        Outline.CLOSEPOLY,
    ]
    ax.add_patch(PathPatch(Outline(points, codes), fc=color, ec="none"))


def column_chart(
    plt, ax, groups: list[str], values: dict[str, list[float]], top: float
):
    """Thin cache-off and cache-on columns per group, each with its value on top."""
    ax.set_ylim(0, top)
    ax.set_xlim(-0.6, len(groups) - 0.4)
    ax.set_xticks(range(len(groups)), groups)
    ax.grid(axis="x", visible=False)
    for j, mode in enumerate(("off", "on")):
        for i, value in enumerate(values[mode]):
            x = i + (j - 0.5) * 0.24
            rounded_bar(plt, ax, x, value, 0.2, COLOR[mode])
            ax.annotate(
                f"{value:,.0f}",
                (x, value),
                textcoords="offset points",
                xytext=(0, 4),
                ha="center",
                color=INK2,
                fontsize=8,
            )


def memory_pressure(plt, data: dict, path: Path) -> None:
    exp = data["memory_pressure"]
    runs = by_cell(exp["runs"], "prefix_len", "gpu_memory_utilization", "cache")
    prefixes = sorted({k[0] for k in runs})
    levels = sorted({k[1] for k in runs}, reverse=True)
    metrics = [
        ("output_tok_per_s", "output tokens per second", 1650, [0, 500, 1000, 1500]),
        ("running_median", "requests running at once (median)", 140, [0, 40, 80, 120]),
    ]
    fig, grid = plt.subplots(
        len(metrics), len(prefixes), figsize=(7.6, 6.0), sharey="row"
    )
    fig.subplots_adjust(
        left=0.11, right=0.97, top=0.80, bottom=0.1, wspace=0.1, hspace=0.25
    )
    for line, (key, label, top, ticks) in zip(grid, metrics):
        for ax, p in zip(line, prefixes):
            values = {
                m: [med(runs[p, g, m], key) for g in levels] for m in ("off", "on")
            }
            column_chart(plt, ax, [f"{g}" for g in levels], values, top)
        line[0].set_ylabel(label)
        plain_ticks(line[0].yaxis, ticks)
    for ax, p in zip(grid[0], prefixes):
        ax.set_title(f"prefix {p:,} tokens")
    for ax in grid[-1]:
        ax.set_xlabel("gpu_memory_utilization")
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=COLOR[m], label=LABEL[m])
        for m in ("off", "on")
    ]
    heading(
        fig,
        "Less KV-cache memory changes the cache-off server, not the cache-on one",
        "Concurrency 128, median of 3 runs. KV cache: 459,936 tokens at 0.9 and 127,216 at 0.5.\n"
        "With one shared prefix the cache-on server never filled it (see the table).",
    )
    legend(fig, handles, 0.895)
    save(fig, path)


def output_gaps(plt, data: dict, path: Path) -> None:
    out = data["output_repro"]
    gaps = [
        g
        for arm in out["arms"].values()
        for row in arm.values()
        for g in row["top2_gap"]
    ]
    diverged = [
        d["gap_at_divergence"] for rows in out["details"].values() for d in rows
    ]
    width, last = 0.5, 20.0
    if max(diverged) >= width:
        raise ValueError("a divergence lies outside the first bar; redraw this figure")
    counts = [0] * int(last / width)
    for g in gaps:
        counts[min(int(g / width), len(counts) - 1)] += 1
    fig, (ax, zoom) = plt.subplots(
        1, 2, figsize=(9.6, 4.4), gridspec_kw={"width_ratios": [2.6, 1]}
    )
    fig.subplots_adjust(left=0.08, right=0.98, top=0.74, bottom=0.14, wspace=0.22)
    xs = [(i + 0.5) * width for i in range(len(counts))]
    colors = [COLOR["on"]] + [GRAY] * (len(counts) - 1)
    ax.bar(xs, counts, width=width * 0.8, color=colors, linewidth=0)
    ax.annotate(
        f"all {len(diverged)} first divergences are in this bar\n"
        f"({counts[0] / len(gaps):.1%} of all positions)",
        (xs[0], counts[0]),
        xytext=(1.7, max(counts) * 1.09),
        color=INK2,
        fontsize=8.5,
        arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.75},
    )
    ax.set_xlim(-0.3, last + 0.3)
    ax.set_ylim(0, max(counts) * 1.25)
    ax.grid(axis="x", visible=False)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_ylabel("generated positions")
    ax.set_xlabel(
        "log-probability gap between the two most likely tokens (last bar: 19.5 or more)"
    )
    ax.set_title(f"All {len(gaps):,} generated positions")
    values = sorted(set(diverged))
    column = [diverged.count(v) for v in values]
    zoom.set_xlim(-0.6, len(values) - 0.4)
    zoom.set_ylim(0, max(column) * 1.2)
    names = [str(Fraction(v).limit_denominator(64)) for v in values]
    zoom.set_xticks(range(len(values)), names)
    zoom.grid(axis="x", visible=False)
    for i, n in enumerate(column):
        rounded_bar(plt, zoom, i, n, 0.42, COLOR["on"])
        zoom.annotate(
            str(n),
            (i, n),
            textcoords="offset points",
            xytext=(0, 3),
            ha="center",
            color=INK2,
            fontsize=8,
        )
    zoom.set_xlabel("gap at the first differing position")
    zoom.set_ylabel("differing outputs")
    zoom.set_title(f"The {len(diverged)} first divergences")
    heading(
        fig,
        "Outputs diverge only where two tokens are almost tied",
        "Greedy decoding, 8 server starts. Left: how far apart the two most likely tokens "
        "are at every generated position.\nRight: the same gap at the position where two "
        "compared outputs first differ.",
    )
    save(fig, path)


def batching_scaling(plt, data: dict, path: Path) -> None:
    """Throughput and time per token by concurrency when nothing is reused."""
    grid = {c: s for (p, c), s in cells(data["main"]).items() if p == 0}
    concs = sorted(grid)
    rate = [grid[c]["output_tok_per_s_off_median"] for c in concs]
    tpot = [grid[c]["tpot_p50_ms_off_median"] for c in concs]
    linear = [rate[0] * c / concs[0] for c in concs]
    color = COLOR["off"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.6, 4.3))
    fig.subplots_adjust(left=0.075, right=0.98, top=0.7, bottom=0.14, wspace=0.2)

    left.plot(concs, linear, "--", color=MUTED, linewidth=1.25)
    left.plot(concs, rate, "-o", color=color)
    left.set_yscale("log")
    concurrency_axis(left, concs)
    plain_ticks(left.yaxis, [30, 100, 300, 1000, 3000])
    left.set_ylim(22, 7500)
    for c, value in zip(concs, rate):
        left.annotate(
            f"{value:,.0f}",
            (c, value),
            xytext=(7, -11),
            textcoords="offset points",
            color=INK,
        )
    left.annotate(
        "if output grew in\nproportion to concurrency",
        (concs[-2], linear[-2]),
        xytext=(-12, 10),
        textcoords="offset points",
        ha="right",
        color=INK2,
        fontsize=8,
    )
    left.set_title("Output tokens per second (log scale)")
    left.set_xlabel("concurrency (requests in flight)")

    low = [grid[c]["tpot_p50_ms_off_min"] for c in concs]
    high = [grid[c]["tpot_p50_ms_off_max"] for c in concs]
    right.vlines(concs, low, high, color=color, linewidth=1.5, alpha=0.45)
    right.plot(concs, tpot, "-o", color=color)
    concurrency_axis(right, concs)
    right.set_ylim(0, max(high) * 1.25)
    for c, value in zip(concs, tpot):
        right.annotate(
            f"{value:.1f}",
            (c, value),
            xytext=(0, 9),
            textcoords="offset points",
            ha="center",
            color=INK,
        )
    right.set_title("Time per output token, p50 (ms)")
    right.set_xlabel("concurrency (requests in flight)")

    heading(
        fig,
        f"Batching alone: {rate[-1] / rate[0]:.0f} times the output for "
        f"{tpot[-1] / tpot[0]:.1f} times the time per token",
        f"No shared prefix, cache off; concurrency {concs[0]} to {concs[-1]}; "
        "median of 3 runs, bars show their range.\n"
        f"{SETUP}; 256 prompt + 128 output tokens per request.",
    )
    save(fig, path)


FIGURES = {
    "fig01_speedup_grid": speedup_grid,
    "fig02_throughput_by_concurrency": throughput_sweep,
    "fig03_speedup_by_prefix": speedup_by_prefix,
    "fig04_ttft": ttft,
    "fig05_tpot_e2e": tpot_e2e,
    "fig06_latency_vs_throughput": latency_vs_throughput,
    "fig07_prompt_tokens_computed": prefill_rate,
    "fig08_pair_ratios": pair_ratios,
    "fig09_block_boundary": block_boundary,
    "fig10_memory_pressure": memory_pressure,
    "fig11_output_gaps": output_gaps,
    "fig12_batching_scaling": batching_scaling,
}


def write(data: dict, out_dir: Path) -> list[Path]:
    plt = pyplot()
    paths = []
    for name, draw in FIGURES.items():
        path = Path(out_dir) / f"{name}.png"
        draw(plt, data, path)
        paths.append(path)
    plt.close("all")
    return paths

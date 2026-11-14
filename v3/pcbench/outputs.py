"""Output-reproducibility diagnostic (not a performance measurement).

When greedy decoding gives a different text with the cache on than with the
cache off, the cache is only one possible cause. Batching changes the order of
floating-point operations too, so two runs in the SAME mode can also differ.
This tool separates the cases. For every "arm" (cache mode x concurrency x
fresh server instance) it sends the same prompts twice and keeps, per output
token, its id, and the log-probability gap between the two most likely tokens.
Before the first pass one extra prompt per prompt family (a "primer") is sent,
so that with the cache on every compared prompt finds its prefix cached.

It then compares arms and passes pairwise and reports, for each comparison,
how many outputs are identical and, for those that are not, where they first
diverge and how close the two best tokens were at that position.

This module is not part of the measurement code hash: it measures nothing that
enters the performance tables.
"""

import csv
import io
import json
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
import yaml

from . import PROTOCOL_VERSION, envinfo, ident, workload
from .metrics import counter_deltas, snapshot
from .server import running_server
from .store import (
    FAILED,
    RUNNING,
    VALIDATED,
    RunError,
    atomic_write_json,
    atomic_write_text,
    now,
    read_json,
    read_state,
    write_state,
)

MODES = ("off", "on")
# A shared preamble followed by one question, like a system prompt in a real
# service. Written for this diagnostic.
NATURAL_PREAMBLE = (
    "You are the help desk assistant of the Harbour Street public library. "
    "Answer briefly and only with what the notes below support.\n\n"
    "Notes for staff. The library is open from nine in the morning to eight in "
    "the evening on weekdays and from ten to five on Saturdays. It is closed on "
    "Sundays and on public holidays. A library card is free for anyone who "
    "lives, works or studies in the district; visitors can buy a three-month "
    "card at the front desk. A card holder may borrow up to twelve items at a "
    "time. Books and audiobooks are lent for three weeks, films and games for "
    "one week. A loan can be renewed twice unless another reader has reserved "
    "the item. Reserved items are kept at the front desk for seven days. Late "
    "returns cost twenty cents per item per day, up to a maximum of six "
    "euros per item; no fee is charged for children's books. Lost items are "
    "charged at the replacement price plus a handling fee of four euros. The "
    "study rooms on the second floor can be booked for two hours a day, up to "
    "a week in advance, at the front desk or on the website. Printing costs "
    "ten cents per page in black and white and forty cents in colour; scanning "
    "is free. The quiet reading room is on the third floor; phone calls are "
    "allowed only in the entrance hall. Donations of books are accepted on "
    "Tuesdays and Thursdays. The reading group meets on the first Wednesday of "
    "each month at six in the evening, and the homework club for school "
    "children runs on Mondays and Thursdays from four to six.\n\n"
    "Question: "
)
NATURAL_QUESTIONS = [
    "When is the library open on Saturdays?",
    "How many items can I borrow at once?",
    "How long can I keep a film?",
    "What does it cost if I return a book five days late?",
    "Can I renew a book that someone else has reserved?",
    "How do I book a study room?",
    "What is the price of a colour print?",
    "Where am I allowed to make a phone call?",
    "On which days can I donate books?",
    "When does the reading group meet?",
    "I am visiting the city for a month. Can I get a card?",
    "What happens if I lose a library book?",
    "Is there a late fee for children's books?",
    "How long is a reserved item kept for me?",
    "When does the homework club take place?",
    "Is the library open on public holidays?",
]


def load_design(path: Path) -> dict:
    with open(path) as f:
        design = yaml.safe_load(f)
    for key in (
        "name",
        "batch",
        "model",
        "model_revision",
        "server",
        "decode",
        "cases",
        "concurrency",
        "instances",
        "passes",
    ):
        if key not in design:
            raise RunError(f"output spec is missing `{key}`")
    if design["cases"]["natural"] >= len(NATURAL_QUESTIONS):
        raise RunError(
            f"at most {len(NATURAL_QUESTIONS) - 1} natural prompts are available"
        )
    if design["instances"] < 2 or design["passes"] < 2:
        raise RunError("the comparisons need at least 2 instances and 2 passes")
    return design


def build_cases(tok, design: dict) -> list[dict]:
    """The compared prompts and, per family, one primer that is sent first."""
    c = design["cases"]
    texts, _ids = workload.build_prompts(
        tok,
        c["prefix_len"],
        c["suffix_len"],
        c["synthetic"] + 1,
        c["seed"],
        c["block_size"],
    )
    cases = [
        {"case": f"syn{i:02d}", "family": "synthetic", "role": "case", "prompt": t}
        for i, t in enumerate(texts[:-1])
    ]
    cases.append(
        {
            "case": "syn_primer",
            "family": "synthetic",
            "role": "primer",
            "prompt": texts[-1],
        }
    )
    questions = NATURAL_QUESTIONS[: c["natural"]]
    for name, role, question in [
        *((f"nat{i:02d}", "case", q) for i, q in enumerate(questions)),
        ("nat_primer", "primer", NATURAL_QUESTIONS[-1]),
    ]:
        if c["natural"]:
            cases.append(
                {
                    "case": name,
                    "family": "natural",
                    "role": role,
                    "prompt": NATURAL_PREAMBLE + question + "\nAnswer:",
                }
            )
    for case in cases:
        ids = tok.encode(case["prompt"], add_special_tokens=False)
        case["prompt_tokens"] = len(ids)
        case["input_ids_sha256"] = ident.sha256_json(ids)
    return cases


def arms(design: dict) -> list[dict]:
    """Every arm, with the two cache modes of a setting next to each other."""
    out = []
    for conc in design["concurrency"]:
        for instance in range(1, design["instances"] + 1):
            for mode in MODES if instance % 2 else MODES[::-1]:
                out.append(
                    {
                        "arm": f"c{conc:03d}_{mode}_s{instance}",
                        "mode": mode,
                        "concurrency": conc,
                        "instance": instance,
                    }
                )
    return out


def server_cfg(design: dict, mode: str) -> dict:
    return {
        "model": design["model"],
        "model_revision": design["model_revision"],
        "server": {**design["server"], "prefix_caching": mode == "on"},
    }


def parse_completion(body: dict, want_tokens: int) -> dict:
    """Token ids and, at every position, the gap between the two best tokens."""
    choice = body["choices"][0]
    logprobs = choice.get("logprobs")
    if not logprobs:
        raise RunError("the server returned no log-probabilities")
    tokens = logprobs["tokens"]
    if len(tokens) != want_tokens:
        raise RunError(f"got {len(tokens)} output tokens, expected {want_tokens}")
    ids, gaps, runner_up = [], [], []
    for token, top in zip(tokens, logprobs["top_logprobs"]):
        if not token.startswith("token_id:"):
            raise RunError("the server did not return tokens as token ids")
        ids.append(int(token.split(":", 1)[1]))
        ranked = sorted((top or {}).items(), key=lambda kv: kv[1], reverse=True)
        if len(ranked) < 2:
            raise RunError("fewer than two log-probabilities at a position")
        gaps.append(round(ranked[0][1] - ranked[1][1], 6))
        other = next(k for k, _ in ranked if k != token)
        runner_up.append(int(other.split(":", 1)[1]))
    return {
        "token_ids": ids,
        "top2_gap": gaps,
        "runner_up": runner_up,
        "text": choice["text"],
    }


def send_case(design: dict, case: dict) -> dict:
    d = design["decode"]
    payload = {
        "model": design["model"],
        "prompt": case["prompt"],
        "max_tokens": d["max_tokens"],
        "temperature": d["temperature"],
        "ignore_eos": d["ignore_eos"],
        "logprobs": d["logprobs"],
        "return_tokens_as_token_ids": True,
    }
    url = f"http://localhost:{design['server']['port']}/v1/completions"
    r = requests.post(url, json=payload, timeout=design["request_timeout_s"])
    if r.status_code != 200:
        raise RunError(f"{case['case']}: HTTP {r.status_code}: {r.text[:200]}")
    return {
        "case": case["case"],
        "family": case["family"],
        **parse_completion(r.json(), d["max_tokens"]),
    }


def check_pass(design: dict, arm: dict, compared: list[dict], hits: list[dict]) -> None:
    """The server must have seen what we sent, in the cache state the arm names."""
    this = hits[-1]
    want_tokens = sum(c["prompt_tokens"] for c in compared)
    if this["requests"] != len(compared) or this["prompt_tokens"] != want_tokens:
        raise RunError(
            f"pass {this['pass']}: the server counted {this['requests']} requests and "
            f"{this['prompt_tokens']} prompt tokens, expected {len(compared)} and "
            f"{want_tokens}"
        )
    if arm["mode"] == "off":
        if this["cache_hit_tokens"]:
            raise RunError(
                f"pass {this['pass']}: the cache is off but "
                f"{this['cache_hit_tokens']} cached tokens were reused"
            )
        return
    c = design["cases"]
    shared = c["prefix_len"] - c["prefix_len"] % c["block_size"]
    least = shared * sum(x["family"] == "synthetic" for x in compared)
    if this["pass"] == 1 and this["cache_hit_tokens"] < least:
        raise RunError(
            f"pass 1: only {this['cache_hit_tokens']} cached tokens were reused, "
            f"expected at least {least}"
        )
    if this["pass"] > 1 and this["cache_hit_tokens"] <= hits[0]["cache_hit_tokens"]:
        raise RunError(
            f"pass {this['pass']}: the repeated prompts did not reuse more cached "
            "tokens than the first pass"
        )


def settled_snapshot(
    port: int, arm_dir: Path, name: str, base: dict, requests: int, wait_s: float = 15
) -> dict:
    """A /metrics snapshot that includes the requests we already have answers for.

    The server may count a request a moment after it has answered it, so the
    snapshot is repeated until `requests` more requests than in `base` are
    counted. If that never happens the last snapshot is returned and the
    check of the pass reports the numbers.
    """
    deadline = time.monotonic() + wait_s
    while True:
        snap = snapshot(port, arm_dir, name)
        counted = snap["request_success"] - base["request_success"]
        if counted >= requests or time.monotonic() >= deadline:
            return snap
        time.sleep(0.2)


def run_arm(design: dict, cases: list[dict], arm: dict, arm_dir: Path) -> None:
    arm_dir.mkdir(parents=True, exist_ok=True)
    status = {"state": RUNNING, **arm, "started_at": now()}
    write_state(arm_dir, status)
    port = design["server"]["port"]
    primers = [c for c in cases if c["role"] == "primer"]
    compared = [c for c in cases if c["role"] == "case"]
    try:
        rows, hits = [], []
        with running_server(server_cfg(design, arm["mode"]), arm_dir) as server:
            fresh = snapshot(port, arm_dir, "metrics_fresh")
            for primer in primers:
                send_case(design, primer)
            before = settled_snapshot(
                port, arm_dir, "metrics_pass0", fresh, len(primers)
            )
            if before["request_success"] - fresh["request_success"] != len(primers):
                raise RunError("the server did not count the primer requests")
            for n in range(1, design["passes"] + 1):
                with ThreadPoolExecutor(max_workers=arm["concurrency"]) as pool:
                    results = list(pool.map(lambda c: send_case(design, c), compared))
                server.ensure_alive(f"during pass {n}")
                after = settled_snapshot(
                    port, arm_dir, f"metrics_pass{n}", before, len(compared)
                )
                delta = counter_deltas(before, after)
                hits.append(
                    {
                        "pass": n,
                        "requests": delta["request_success"],
                        "prompt_tokens": delta["prompt_tokens"],
                        "cache_hit_tokens": delta["prefix_cache_hits"],
                    }
                )
                check_pass(design, arm, compared, hits)
                before = after
                rows += [{"pass": n, **r} for r in results]
        text = "".join(json.dumps(r) + "\n" for r in rows)
        atomic_write_text(arm_dir / "outputs.jsonl", text)
        status.update(
            state=VALIDATED,
            finished_at=now(),
            passes=hits,
            outputs_sha256=ident.sha256_bytes(text.encode()),
        )
        write_state(arm_dir, status)
    except BaseException as e:
        status.update(state=FAILED, finished_at=now(), error=f"{type(e).__name__}: {e}")
        write_state(arm_dir, status)
        raise


def load_arm(arm_dir: Path) -> dict[tuple[int, str], dict] | None:
    """Outputs of a finished arm by (pass, case); None if the arm is not valid."""
    status = read_state(arm_dir)
    path = arm_dir / "outputs.jsonl"
    if status["state"] != VALIDATED or not path.is_file():
        return None
    if ident.sha256_file(path) != status.get("outputs_sha256"):
        return None
    try:
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        return {(r["pass"], r["case"]): r for r in rows}
    except (ValueError, KeyError):
        return None


def first_end(token_ids: list[int], end_ids: set[int]) -> int | None:
    """Position of the first end-of-text token, where a normal request stops."""
    return next((i for i, t in enumerate(token_ids) if t in end_ids), None)


def compare(a: list[dict], b: list[dict], end_ids: set[int] = frozenset()) -> dict:
    """Compare two lists of outputs for the same cases, in the same order."""
    differing = []
    all_gaps = [g for row in a for g in row["top2_gap"]]
    for x, y in zip(a, b):
        if x["token_ids"] == y["token_ids"]:
            continue
        pos = next(
            i for i, (p, q) in enumerate(zip(x["token_ids"], y["token_ids"])) if p != q
        )
        end = first_end(x["token_ids"], end_ids)
        differing.append(
            {
                "case": x["case"],
                "first_divergence": pos,
                "gap_at_divergence": x["top2_gap"][pos],
                "other_took_runner_up": y["token_ids"][pos] == x["runner_up"][pos],
                # A request without ignore_eos stops at the first end token, so
                # only a divergence up to that point changes what a client gets.
                "within_answer": end is None or pos <= end,
            }
        )
    gaps = [d["gap_at_divergence"] for d in differing]
    positions = [d["first_divergence"] for d in differing]
    return {
        "cases": len(a),
        "identical": len(a) - len(differing),
        "different": len(differing),
        "different_within_answer": sum(d["within_answer"] for d in differing),
        "median_first_divergence": statistics.median(positions) if differing else None,
        "median_gap_at_divergence": statistics.median(gaps) if differing else None,
        "max_gap_at_divergence": max(gaps) if differing else None,
        "runner_up_swaps": sum(d["other_took_runner_up"] for d in differing),
        "median_gap_all_positions": statistics.median(all_gaps) if all_gaps else None,
        "differing": differing,
    }


def comparisons(design: dict) -> list[tuple[str, tuple, tuple]]:
    """(label, left, right); a side is (mode, concurrency, instance, pass)."""
    out = []
    for c in design["concurrency"]:
        out += [
            (f"c{c}: cache off, two fresh servers", ("off", c, 1, 1), ("off", c, 2, 1)),
            (f"c{c}: cache on, two fresh servers", ("on", c, 1, 1), ("on", c, 2, 1)),
            (
                f"c{c}: cache off, same server asked twice",
                ("off", c, 1, 1),
                ("off", c, 1, 2),
            ),
            (
                f"c{c}: cache on, same server asked twice (2nd time fully cached)",
                ("on", c, 1, 1),
                ("on", c, 1, 2),
            ),
            (
                f"c{c}: cache off vs on (prefix reused)",
                ("off", c, 1, 1),
                ("on", c, 1, 1),
            ),
            (
                f"c{c}: cache off vs on (whole prompt reused)",
                ("off", c, 1, 1),
                ("on", c, 1, 2),
            ),
        ]
    concs = design["concurrency"]
    for mode in MODES:
        for other in concs[1:]:
            out.append(
                (
                    f"cache {mode}: concurrency {concs[0]} vs {other}",
                    (mode, concs[0], 1, 1),
                    (mode, other, 1, 1),
                )
            )
    return out


def analyze(exp_dir: Path) -> list[dict]:
    """Write comparison.csv and comparison_details.json from the finished arms."""
    exp_dir = Path(exp_dir)
    design = read_json(exp_dir / "design.json")
    end_ids = set(design["decode"].get("end_token_ids", []))
    lines = (exp_dir / "cases.jsonl").read_text().splitlines()
    cases = [c for c in map(json.loads, lines) if c["role"] == "case"]
    loaded = {a["arm"]: load_arm(exp_dir / "arms" / a["arm"]) for a in arms(design)}
    rows, details = [], {}
    for label, left, right in comparisons(design):
        names = [f"c{k[1]:03d}_{k[0]}_s{k[2]}" for k in (left, right)]
        if any(loaded.get(n) is None for n in names):
            continue
        for family in ("synthetic", "natural"):
            ids = [c["case"] for c in cases if c["family"] == family]
            if not ids:
                continue
            a = [loaded[names[0]][(left[3], i)] for i in ids]
            b = [loaded[names[1]][(right[3], i)] for i in ids]
            result = compare(a, b, end_ids)
            details[f"{label} | {family}"] = result.pop("differing")
            rows.append({"comparison": label, "family": family, **result})
    buf = io.StringIO()
    if rows:
        writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    atomic_write_text(exp_dir / "comparison.csv", buf.getvalue())
    atomic_write_json(exp_dir / "comparison_details.json", details)
    return rows


def report(exp_dir: Path) -> int:
    rows = analyze(exp_dir)
    print(f"{'comparison':66s} {'prompts':10s} identical")
    for r in rows:
        print(
            f"{r['comparison']:66s} {r['family']:10s} {r['identical']:3d} of {r['cases']}"
        )
    return 0 if rows else 1


def experiment_dir(design: dict, results_root: Path) -> Path:
    return Path(results_root) / f"{design['name']}_b{design['batch']}"


def run(spec_path: Path, results_root: Path, tok=None, env: dict | None = None) -> int:
    """Run (or resume) the diagnostic and write the comparison table."""
    design = load_design(spec_path)
    exp_dir = experiment_dir(design, results_root)
    env = env or envinfo.capture()
    if env.get("source_dirty"):
        raise RunError(
            "there are uncommitted changes under v3/; commit them first so the "
            "outputs can be traced to a commit"
        )
    exp_dir.mkdir(parents=True, exist_ok=True)
    design = {
        **design,
        "protocol_version": PROTOCOL_VERSION,
        "env_identity": envinfo.env_identity(env),
        "tool_code_sha256": ident.code_fingerprint(Path(__file__).read_text()),
        "git_commit": env["git_commit"],
    }
    path = exp_dir / "design.json"
    if path.is_file():
        old = read_json(path)
        changed = [k for k in design if k != "git_commit" and old.get(k) != design[k]]
        if changed:
            raise RunError(
                f"{exp_dir} was started with a different design ({changed}); "
                "raise `batch` in the spec to start a new one"
            )
    else:
        atomic_write_json(exp_dir / "environment.json", env)
        atomic_write_json(path, design)
    tok = tok or workload.load_tokenizer(design["model"], design["model_revision"])
    cases = build_cases(tok, design)
    text = "".join(json.dumps(c) + "\n" for c in cases)
    cases_path = exp_dir / "cases.jsonl"
    if cases_path.is_file() and cases_path.read_text() != text:
        raise RunError("the prompts differ from the ones this diagnostic started with")
    atomic_write_text(cases_path, text)
    plan = arms(design)
    for i, arm in enumerate(plan, 1):
        arm_dir = exp_dir / "arms" / arm["arm"]
        if load_arm(arm_dir) is not None:
            print(f"[arm {i}/{len(plan)}] {arm['arm']}: already complete", flush=True)
            continue
        if arm_dir.exists():
            # Keep what a failed attempt left, under a new name.
            n = len(list(arm_dir.parent.glob(arm["arm"] + ".failed*"))) + 1
            arm_dir.rename(arm_dir.with_name(f"{arm['arm']}.failed{n}"))
        print(f"[arm {i}/{len(plan)}] {arm['arm']}", flush=True)
        try:
            run_arm(design, cases, arm, arm_dir)
        except (RunError, requests.RequestException) as e:
            print(f"  FAILED: {e}", flush=True)
            return 1
    return report(exp_dir)

"""The output-reproducibility diagnostic, against the fake vLLM."""

import csv
import hashlib

import pytest
import yaml
from v3_helpers import MODEL, V3, WordTok, fake_env, free_port

from pcbench import cli, outputs, store
from pcbench.store import RunError


class AnyTok(WordTok):
    """Word tokenizer that also accepts ordinary text (for the English prompts)."""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids = []
        for word in text.split():
            if word[0] == "w" and word[1:].isdigit():
                ids.append(int(word[1:]))
            else:
                ids.append(
                    5000 + int(hashlib.sha256(word.encode()).hexdigest()[:6], 16)
                )
        return ids


def write_design(folder, **over):
    design = {
        "name": "out",
        "batch": 1,
        "model": MODEL,
        "model_revision": "testrev",
        "server": {
            "port": free_port(),
            "max_model_len": 8192,
            "gpu_memory_utilization": 0.9,
            "max_num_seqs": 256,
            "max_num_batched_tokens": 2048,
            "generation_config": "vllm",
            "seed": 0,
        },
        "decode": {
            "max_tokens": 8,
            "temperature": 0.0,
            "ignore_eos": True,
            "logprobs": 5,
            "end_token_ids": [151643],
        },
        "cases": {
            "synthetic": 3,
            "natural": 2,
            "prefix_len": 32,
            "suffix_len": 16,
            "block_size": 16,
            "seed": 1,
        },
        "concurrency": [1, 4],
        "instances": 2,
        "passes": 2,
        "request_timeout_s": 30,
        **over,
    }
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "out.yaml"
    path.write_text(yaml.safe_dump(design))
    return path


def go(spec, tmp_path) -> int:
    return outputs.run(spec, tmp_path / "r", tok=AnyTok(), env=fake_env())


def table(exp):
    with open(exp / "comparison.csv", newline="") as f:
        return {(r["comparison"], r["family"]): r for r in csv.DictReader(f)}


def test_deterministic_server_gives_identical_outputs_everywhere(tmp_path, capsys):
    spec = write_design(tmp_path)
    assert go(spec, tmp_path) == 0
    exp = tmp_path / "r" / "out_b1"
    arm_dirs = sorted(d.name for d in (exp / "arms").iterdir())
    assert arm_dirs == [
        f"c{c}_{m}_s{i}" for c in ("001", "004") for m in ("off", "on") for i in (1, 2)
    ]
    rows = table(exp)
    assert len(rows) == (6 * 2 + 2) * 2  # comparisons x prompt families
    for (label, family), r in rows.items():
        assert (
            r["identical"] == r["cases"] == ("3" if family == "synthetic" else "2")
        ), label
        assert (r["different"], r["median_gap_at_divergence"]) == ("0", "")
    # What each pass found in the cache is on record. The primers are not counted.
    on = store.read_json(exp / "arms" / "c004_on_s1" / "status.json")["passes"]
    off = store.read_json(exp / "arms" / "c004_off_s1" / "status.json")["passes"]
    assert [p["requests"] for p in on] == [p["requests"] for p in off] == [5, 5]
    assert (
        on[0]["cache_hit_tokens"] >= 3 * 32
    )  # every synthetic prompt found its prefix
    assert on[1]["cache_hit_tokens"] > on[0]["cache_hit_tokens"]  # whole prompts cached
    assert [p["cache_hit_tokens"] for p in off] == [0, 0]
    design = store.read_json(exp / "design.json")
    assert design["env_identity"]["gpu_models"] == ["Fake GPU"]
    assert len(design["tool_code_sha256"]) == 64
    roles = [
        c["role"]
        for c in map(yaml.safe_load, (exp / "cases.jsonl").read_text().splitlines())
    ]
    assert roles.count("case") == 5 and roles.count("primer") == 2
    saved = (exp / "arms" / "c001_on_s1" / "outputs.jsonl").read_text().splitlines()
    assert len(saved) == 2 * 5 and "primer" not in "".join(saved)
    # a second call finds everything done and starts no server
    capsys.readouterr()
    assert go(spec, tmp_path) == 0
    out = capsys.readouterr().out
    assert out.count("already complete") == 8 and "server stopped" not in out
    # the table can be rebuilt from the saved outputs alone
    before = (exp / "comparison.csv").read_bytes()
    (exp / "comparison.csv").unlink()
    assert (
        cli.main(
            [
                "outputs",
                str(spec),
                "--results-root",
                str(tmp_path / "r"),
                "--analyze-only",
            ]
        )
        == 0
    )
    assert (exp / "comparison.csv").read_bytes() == before


def test_divergence_is_located_and_attributed(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_SERVE_NONDET", "1")
    monkeypatch.setenv("FAKE_SERVE_END_AT", "6")
    spec = write_design(tmp_path, concurrency=[1])
    assert go(spec, tmp_path) == 0
    rows = table(tmp_path / "r" / "out_b1")
    assert len(rows) == 6 * 2
    for family, n in (("synthetic", "3"), ("natural", "2")):
        fresh = rows[("c1: cache off, two fresh servers", family)]
        twice = rows[("c1: cache off, same server asked twice", family)]
        assert fresh["identical"] == n
        assert (twice["identical"], twice["different"]) == ("0", n)
        assert twice["different_within_answer"] == n  # diverges before the end token
        assert float(twice["median_first_divergence"]) == 5
        assert float(twice["median_gap_at_divergence"]) == pytest.approx(0.001)
        assert twice["runner_up_swaps"] == n  # the other run took the second-best token
        assert float(twice["median_gap_all_positions"]) == pytest.approx(2.0)
    details = store.read_json(tmp_path / "r" / "out_b1" / "comparison_details.json")
    assert details["c1: cache off, same server asked twice | synthetic"][0] == {
        "case": "syn00",
        "first_divergence": 5,
        "gap_at_divergence": 0.001,
        "other_took_runner_up": True,
        "within_answer": True,
    }


def test_a_divergence_after_the_end_token_is_counted_separately(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_SERVE_NONDET", "1")
    monkeypatch.setenv("FAKE_SERVE_END_AT", "3")
    spec = write_design(tmp_path, concurrency=[1])
    assert go(spec, tmp_path) == 0
    twice = table(tmp_path / "r" / "out_b1")[
        ("c1: cache on, same server asked twice (2nd time fully cached)", "natural")
    ]
    assert (twice["different"], twice["different_within_answer"]) == ("2", "0")


def test_compare_counts_and_positions():
    def row(case, ids, gaps=None, alt=None):
        return {
            "case": case,
            "token_ids": ids,
            "top2_gap": gaps or [1.0] * len(ids),
            "runner_up": alt or [0] * len(ids),
        }

    a = [
        row("x", [1, 2, 3]),
        row("y", [4, 5, 6], [1.0, 0.02, 1.0], [0, 9, 0]),
        row("z", [7, 99, 9]),
    ]
    b = [row("x", [1, 2, 3]), row("y", [4, 9, 1]), row("z", [7, 99, 5])]
    result = outputs.compare(a, b, {99})
    assert (result["identical"], result["different"]) == (1, 2)
    assert [d["first_divergence"] for d in result["differing"]] == [1, 2]
    assert [d["other_took_runner_up"] for d in result["differing"]] == [True, False]
    assert [d["within_answer"] for d in result["differing"]] == [True, False]
    assert result["different_within_answer"] == 1
    assert result["median_gap_at_divergence"] == pytest.approx(0.51)
    assert result["max_gap_at_divergence"] == 1.0
    assert outputs.compare(a, a)["median_gap_at_divergence"] is None


def test_a_failed_arm_is_kept_and_the_run_can_be_repeated(tmp_path, monkeypatch):
    spec = write_design(tmp_path, concurrency=[1])
    monkeypatch.setenv("FAKE_SERVE_HTTP_500_AFTER", "4")
    assert go(spec, tmp_path) == 1
    exp = tmp_path / "r" / "out_b1"
    status = store.read_state(exp / "arms" / "c001_off_s1")
    assert status["state"] == "FAILED" and "HTTP 500" in status["error"]
    assert not (exp / "arms" / "c001_off_s1" / "outputs.jsonl").exists()
    assert not (exp / "comparison.csv").exists()
    monkeypatch.delenv("FAKE_SERVE_HTTP_500_AFTER")
    assert go(spec, tmp_path) == 0
    names = sorted(d.name for d in (exp / "arms").iterdir())
    assert names == [
        "c001_off_s1",
        "c001_off_s1.failed1",
        "c001_off_s2",
        "c001_on_s1",
        "c001_on_s2",
    ]


@pytest.mark.parametrize(
    "always_caching, arm, message",
    [
        (False, "c001_on_s1", "expected at least 96"),
        (True, "c001_off_s1", "the cache is off but"),
    ],
)
def test_an_arm_whose_cache_state_is_not_what_its_name_says_fails(
    tmp_path, monkeypatch, always_caching, arm, message
):
    real = outputs.server_cfg

    def wrong(design, mode):
        cfg = real(design, mode)
        cfg["server"]["prefix_caching"] = always_caching
        return cfg

    monkeypatch.setattr(outputs, "server_cfg", wrong)
    spec = write_design(tmp_path, concurrency=[1])
    assert go(spec, tmp_path) == 1
    status = store.read_state(tmp_path / "r" / "out_b1" / "arms" / arm)
    assert status["state"] == "FAILED" and message in status["error"]


def test_counters_that_lag_behind_the_answers_are_waited_for(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_SERVE_COUNTER_LAG_S", "0.5")
    spec = write_design(tmp_path, concurrency=[4])
    assert go(spec, tmp_path) == 0
    for arm in (tmp_path / "r" / "out_b1" / "arms").iterdir():
        passes = store.read_json(arm / "status.json")["passes"]
        assert [p["requests"] for p in passes] == [5, 5], arm.name


def test_uncommitted_source_is_refused(tmp_path):
    spec = write_design(tmp_path, concurrency=[1])
    with pytest.raises(RunError, match="uncommitted changes"):
        outputs.run(spec, tmp_path / "r", tok=AnyTok(), env=fake_env(source_dirty=True))
    assert not (tmp_path / "r" / "out_b1").exists()


def test_a_started_diagnostic_cannot_change_its_design(tmp_path):
    spec = write_design(tmp_path, concurrency=[1])
    assert go(spec, tmp_path) == 0
    design = yaml.safe_load(spec.read_text())
    design["decode"]["max_tokens"] = 9
    spec.write_text(yaml.safe_dump(design))
    with pytest.raises(RunError, match="different design"):
        go(spec, tmp_path)


def test_tampered_outputs_are_not_used(tmp_path):
    spec = write_design(tmp_path, concurrency=[1])
    assert go(spec, tmp_path) == 0
    arm = tmp_path / "r" / "out_b1" / "arms" / "c001_on_s1"
    assert len(outputs.load_arm(arm)) == 10
    text = (arm / "outputs.jsonl").read_text()
    (arm / "outputs.jsonl").write_text(text.replace("token_id", "token_idz", 1))
    assert outputs.load_arm(arm) is None


@pytest.mark.parametrize(
    "choice, message",
    [
        ({}, "no log-probabilities"),
        (
            {
                "logprobs": {
                    "tokens": ["token_id:1"],
                    "top_logprobs": [{"token_id:1": -0.1, "token_id:2": -1}],
                }
            },
            "expected 2",
        ),
        (
            {
                "logprobs": {
                    "tokens": ["a", "b"],
                    "top_logprobs": [{"a": -0.1, "c": -1}] * 2,
                }
            },
            "token ids",
        ),
        (
            {
                "logprobs": {
                    "tokens": ["token_id:1"] * 2,
                    "top_logprobs": [{"token_id:1": -0.1}] * 2,
                }
            },
            "fewer than two",
        ),
        (
            {"logprobs": {"tokens": ["token_id:1"] * 2, "top_logprobs": [None, None]}},
            "fewer than two",
        ),
    ],
)
def test_unusable_responses_are_refused(choice, message):
    with pytest.raises(RunError, match=message):
        outputs.parse_completion({"choices": [{"text": "", **choice}]}, 2)


def test_parse_completion_reads_the_vllm_format():
    body = {
        "choices": [
            {
                "text": " yes.",
                "logprobs": {
                    "tokens": ["token_id:9", "token_id:13"],
                    "token_logprobs": [-0.2, -0.01],
                    "top_logprobs": [
                        {"token_id:9": -0.2, "token_id:7": -1.7, "token_id:4": -5.0},
                        {"token_id:13": -0.01, "token_id:0": -4.76},
                    ],
                },
            }
        ]
    }
    assert outputs.parse_completion(body, 2) == {
        "token_ids": [9, 13],
        "top2_gap": [1.5, 4.75],
        "runner_up": [7, 0],
        "text": " yes.",
    }


@pytest.mark.parametrize(
    "change, message", [({"instances": 1}, "at least 2"), ({"passes": 1}, "at least 2")]
)
def test_a_design_that_cannot_be_compared_is_refused(tmp_path, change, message):
    with pytest.raises(RunError, match=message):
        outputs.load_design(write_design(tmp_path, **change))


def test_real_spec_and_prompts_are_consistent():
    design = outputs.load_design(V3 / "protocol" / "output_repro.yaml")
    main = yaml.safe_load((V3 / "protocol" / "main.yaml").read_text())
    assert design["server"] == main["server"]
    assert (design["model"], design["model_revision"]) == (
        main["model"],
        main["model_revision"],
    )
    assert len(outputs.arms(design)) == 8
    assert len(set(outputs.NATURAL_QUESTIONS)) == len(outputs.NATURAL_QUESTIONS)
    small = {**design, "cases": {**design["cases"], "prefix_len": 32, "suffix_len": 16}}
    cases = outputs.build_cases(AnyTok(), small)
    compared = [c for c in cases if c["role"] == "case"]
    assert [c["family"] for c in compared].count("synthetic") == 24
    natural = [c["prompt"] for c in compared if c["family"] == "natural"]
    assert len(natural) == 12 and all(
        p.startswith(outputs.NATURAL_PREAMBLE) for p in natural
    )
    assert len({c["prompt"] for c in cases}) == len(cases) == 38
    assert [c["case"] for c in cases if c["role"] == "primer"] == [
        "syn_primer",
        "nat_primer",
    ]

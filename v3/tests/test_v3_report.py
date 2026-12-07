"""The report tool: tables from results_v3, in sync with REPORT.md."""

import json
import shutil

import pytest
from v3_helpers import V3

from pcbench import cli, report
from pcbench.store import RunError

REPO = V3.parent
RESULTS = REPO / "results_v3"

needs_results = pytest.mark.skipif(
    not (RESULTS / "main_b1" / "manifest.json").is_file(),
    reason="results_v3 is not in this checkout",
)


@pytest.fixture(scope="module")
def data():
    return report.load(RESULTS)


@needs_results
def test_committed_tables_and_report_match_the_data():
    docs = [V3 / "REPORT.md", REPO / "README.md"]
    assert report.check(RESULTS, V3 / "report", docs) == []
    args = [
        "report",
        "--check",
        "--results-root",
        str(RESULTS),
        "--out",
        str(V3 / "report"),
    ]
    assert cli.main([*args, "--doc", str(docs[0]), "--doc", str(docs[1])]) == 0


@needs_results
def test_a_changed_number_in_the_report_is_found(tmp_path, capsys):
    out = tmp_path / "report"
    shutil.copytree(V3 / "report" / "tables", out / "tables")
    shutil.copy(V3 / "report" / "provenance.json", out / "provenance.json")
    text = (V3 / "REPORT.md").read_text()
    assert "| 2048 | 1.0751 (0.11%) |" in text
    edited = tmp_path / "REPORT.md"
    edited.write_text(
        text.replace("| 2048 | 1.0751 (0.11%) |", "| 2048 | 1.0851 (0.11%) |")
    )
    assert report.check(RESULTS, out, [edited]) == [
        f"a generated table in {edited} does not match the data"
    ]
    table = out / "tables" / "main_speedup.md"
    table.write_text(table.read_text().replace("8.6699", "8.7"))
    edited.write_text(text)
    assert report.check(RESULTS, out, [edited]) == [f"{table} does not match the data"]
    args = ["report", "--check", "--results-root", str(RESULTS)]
    assert cli.main([*args, "--out", str(out), "--doc", str(edited)]) == 1
    assert "does not match the data" in capsys.readouterr().out


@needs_results
def test_writing_again_changes_nothing(tmp_path):
    out, path = tmp_path / "report", tmp_path / "REPORT.md"
    shutil.copy(V3 / "REPORT.md", path)
    args = ["report", "--no-figures", "--results-root", str(RESULTS)]
    assert cli.main([*args, "--out", str(out), "--doc", str(path)]) == 0
    assert path.read_text() == (V3 / "REPORT.md").read_text()
    committed = sorted(p.name for p in (V3 / "report" / "tables").iterdir())
    assert sorted(p.name for p in (out / "tables").iterdir()) == committed
    for name in committed:
        assert (out / "tables" / name).read_bytes() == (
            V3 / "report" / "tables" / name
        ).read_bytes(), name
    assert not (out / "figures").exists()


@needs_results
def test_every_table_is_built_from_complete_v3_experiments(data):
    prov = report.provenance(data, report.build_tables(data))
    assert {k: v["runs"] for k, v in prov["inputs"].items() if "runs" in v} == {
        "main": 120,
        "block_boundary": 24,
        "memory_pressure": 24,
    }
    for name in report.EXPERIMENTS:
        exp = data[name]
        assert (
            exp["audit"]["complete"] and exp["manifest"]["protocol_version"] == "3.0.0"
        )
        assert all(r["busy_samples"] >= 3 for r in exp["runs"]), name
    assert (
        len({v["measurement_code_sha256"] for v in list(prov["inputs"].values())[:3]})
        == 1
    )
    assert prov["inputs"]["output_repro"]["arms"] == 8


@needs_results
def test_load_is_taken_while_requests_run(data):
    """The window average of runs.csv is diluted; the busy samples are not."""
    runs = data["main"]["runs"]
    assert min(r["gpu_utilization_pct_busy"] for r in runs) > 95
    assert min(r["gpu_utilization_pct_mean"] for r in runs) < 80
    short = [r for r in runs if r["duration_s"] < 60]
    assert all(
        r["gpu_utilization_pct_busy"] > r["gpu_utilization_pct_mean"] for r in short
    )


def test_results_of_v1_and_v2_cannot_be_loaded(tmp_path):
    with pytest.raises(RunError, match="not a frozen v3 experiment"):
        report.load_experiment(REPO / "results_v2")
    old = tmp_path / "old"
    old.mkdir()
    (old / "manifest.json").write_text(json.dumps({"protocol_version": "2.0"}))
    with pytest.raises(RunError, match="not a v3 manifest"):
        report.load_experiment(old)
    (old / "design.json").write_text(json.dumps({"name": "x"}))
    with pytest.raises(RunError, match="not a v3 output diagnostic"):
        report.load_output(old)


def write_attempt(folder, server_rows, gpu_rows, start=100.0, end=120.0):
    folder.mkdir()
    marks = {"main_start": start, "main_end": end}
    (folder / "telemetry.json").write_text(json.dumps({"marks": marks}))
    head = "t,kv_cache_usage_perc,num_requests_running,num_requests_waiting\n"
    (folder / "server_timeseries.csv").write_text(
        head + "".join(",".join(map(str, row)) + "\n" for row in server_rows)
    )
    (folder / "gpu_telemetry.csv").write_text(
        "t,power.draw,utilization.gpu\n"
        + "".join(",".join(map(str, row)) + "\n" for row in gpu_rows)
    )
    return folder


def test_busy_load_leaves_out_idle_samples(tmp_path):
    attempt = write_attempt(
        tmp_path / "a",
        # t, kv, running, waiting; the first three are before the first request
        [
            (98.0, 0.9, 5, 0),  # before the window: ignored even though busy
            (100.0, 0.0, 0, 0),
            (102.0, 0.0, 0, 0),
            (104.0, 0.2, 4, 0),
            (106.0, 0.5, 8, 3),
            (108.0, 0.4, 8, 1),
            (110.0, 0.0, 0, 0),
        ],
        [
            (98.0, 300, 100),
            (100.0, 60, 0),
            (102.0, 60, 0),
            (104.0, 280, 96),
            (106.0, 300, 100),
            (108.0, 290, 98),
            (110.0, 60, 0),
        ],
    )
    load = report.busy_load(attempt)
    assert load["busy_samples"] == 3 and load["window_s"] == 20
    assert load["gpu_utilization_pct_busy"] == pytest.approx(98)
    assert load["gpu_power_w_busy"] == pytest.approx(290)
    assert (load["running_median"], load["waiting_median"]) == (8, 1)
    assert load["kv_cache_usage_busy_max"] == 0.5


def test_busy_load_needs_a_busy_sample(tmp_path):
    attempt = write_attempt(tmp_path / "a", [(104.0, 0.0, 0, 0)], [(104.0, 60, 0)])
    with pytest.raises(RunError, match="no telemetry sample"):
        report.busy_load(attempt)


@pytest.mark.parametrize(
    "geomean, low, high, pairs, want",
    [
        (2.8, 2.79, 2.81, 3, "2.8000 (0.71%)"),
        (1.0097, 1.0095, 1.0098, 3, "1.0097 (0.03%) *"),
        (0.9905, 0.99, 0.991, 3, "0.9905 (0.10%) *"),
        (1.0101, 1.01, 1.0102, 3, "1.0101 (0.02%)"),
        (5.0, 4.94, 5.05, 3, "5.0000 (2.20%) !"),
        (1.0, 0.98, 1.02, 3, "1.0000 (4.00%) * !"),
        (3.0, 3.0, 3.0, 2, "3.0000 (0.00%) [2 of 3 pairs]"),
    ],
)
def test_cells_carry_the_reading_rules(geomean, low, high, pairs, want):
    row = {
        "speedup_geomean": geomean,
        "speedup_min": low,
        "speedup_max": high,
        "pairs": pairs,
        "planned_pairs": 3,
    }
    assert report.speedup_cell(row) == want


def test_generated_blocks_are_replaced_and_unknown_ones_refused():
    text = (
        "intro\n<!-- BEGIN GENERATED: a -->\nold\n<!-- END GENERATED: a -->\n"
        "middle\n<!-- BEGIN GENERATED: b -->\n<!-- END GENERATED: b -->\nend\n"
    )
    want = (
        "intro\n<!-- BEGIN GENERATED: a -->\nA1\nA2\n<!-- END GENERATED: a -->\n"
        "middle\n<!-- BEGIN GENERATED: b -->\nB\n<!-- END GENERATED: b -->\nend\n"
    )
    tables = {"a": "A1\nA2\n", "b": "B\n", "unused": "U\n"}
    assert report.sync_text(text, tables) == want
    assert report.sync_text(want, tables) == want
    with pytest.raises(RunError, match="unknown table `c`"):
        report.sync_text(text.replace(": b -->", ": c -->"), tables)


def request(sent: float, ttft: float, e2e: float) -> dict:
    return {"start_s": sent, "ttft_s": ttft, "e2e_s": e2e}


def test_a_request_joins_a_batch_only_if_older_ones_keep_generating():
    # In step: the second pair is sent when the first pair has finished.
    in_step = [request(0, 1, 10), request(0, 1, 10)]
    in_step += [request(10, 1, 10), request(10, 1, 10)]
    assert report.joined_running_batch(in_step, 2) == (0, 2)
    # Staggered: each request gets its first token while the one before it,
    # which was generating when it was sent, is still generating.
    staggered = [request(0, 1, 5), request(2, 1, 10), request(5, 1, 10)]
    assert report.joined_running_batch(staggered, 1) == (2, 2)
    assert report.joined_running_batch(staggered[::-1], 1) == (2, 2)
    # Run to completion: sent at 4, first token at 11, after the other ended.
    waited = [request(0, 1, 10), request(4, 7, 16)]
    assert report.joined_running_batch(waited, 1) == (0, 1)
    # Same wave: the older request had no token yet when the newer was sent.
    same_wave = [request(0, 5, 10), request(1, 5, 10)]
    assert report.joined_running_batch(same_wave, 1) == (0, 1)


def test_shares_are_rounded_down():
    assert report.share_range([(74, 492), (0, 492), (28, 492)]) == "0% to 15%"
    assert report.share_range([(372, 372)] * 3) == "100%"
    assert report.share_range([(371, 372), (372, 372)]) == "99% to 100%"


@needs_results
def test_batching_table_reads_the_runs_without_a_shared_prefix(data):
    lines = report.batching_scaling(data["main"]).splitlines()[2:6]
    assert [line.split(" | ")[0] for line in lines] == ["| 1", "| 8", "| 32", "| 128"]
    assert lines[0].startswith("| 1 | 1 | 35.4 | 1.0 | ") and lines[0].endswith("| - |")
    assert lines[3].startswith("| 128 | 116 | 1,795.5 | 50.7 | ")
    assert lines[3].endswith("| 100% |")
    cache_off = report.main_throughput(data["main"]).splitlines()[2]
    for line in lines:
        assert f" {line.split(' | ')[2]} -> " in cache_off
    with pytest.raises(RunError, match="no run without a shared prefix"):
        report.batching_scaling(data["block_boundary"])


@needs_results
def test_figures_are_drawn(data, tmp_path):
    pytest.importorskip("matplotlib")
    from pcbench import figures

    paths = figures.write(data, tmp_path)
    committed = sorted(p.name for p in (V3 / "report" / "figures").glob("*.png"))
    assert sorted(p.name for p in paths) == committed
    assert all(p.stat().st_size > 20_000 for p in paths)
    for name in committed:
        assert f"report/figures/{name}" in (V3 / "REPORT.md").read_text(), name

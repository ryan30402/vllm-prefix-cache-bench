# v3 report files

Everything here is generated from `results_v3/` by

    python v3/bench.py report

and nothing here is edited by hand. The report itself is [../REPORT.md](../REPORT.md).

| Path | Content |
|---|---|
| `tables/*.md` | every table of the report, plus the full versions of the tables the report shows in part (`main_latency.md`, `main_load.md`) and the reliability checks of the two diagnostics |
| `tables/load_by_run.csv` | load of each of the 168 runs, recomputed from the raw telemetry samples taken while requests were running |
| `figures/*.png` | the figures of the report; every number in a figure is also in a table |
| `provenance.json` | manifest hash, source commit and table hashes of every input, the hash of the report code and of every generated table |

`python v3/bench.py report --check` writes nothing and fails if a table here
in REPORT.md or in the README of the repository differs from the data. The
tests run it and also draw every figure. Figures are not compared byte for
byte, because the PNG bytes depend on the matplotlib build.

## Reading the figures

- Cache on is always blue, cache off always orange. fig12 shows cache-off
  runs only and is orange for that reason.
- A quantity with an order (concurrency in fig03, the ratio in fig01) is one
  blue hue from light to dark.
- The colours were checked for colour-blind separation and contrast before
  use: `#2a78d6` / `#eb6834` for the two modes, `#86b6ef` `#3987e5` `#1c5cab`
  `#0d366b` for the four concurrency levels.
- Latency axes are logarithmic and say so. The block-boundary figure does not
  start at zero and says so.
- Small multiples share their y axis within a row.

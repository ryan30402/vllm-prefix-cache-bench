| Prefix tokens | Concurrency 1 | Concurrency 8 | Concurrency 32 | Concurrency 128 |
|---|---|---|---|---|
| 0 | 1.0002 (0.02%) * | 1.0000 (0.11%) * | 1.0008 (0.34%) * | 0.9994 (0.24%) * |
| 256 | 1.0097 (0.03%) * | 1.0696 (0.04%) | 1.2237 (0.49%) | 1.5393 (0.14%) |
| 1024 | 1.0365 (0.10%) | 1.2678 (0.21%) | 1.9132 (0.24%) | 3.2780 (0.32%) |
| 2048 | 1.0751 (0.11%) | 1.5368 (0.28%) | 2.7999 (0.04%) | 5.6182 (0.45%) |
| 4096 | 1.1530 (0.22%) | 2.0826 (0.17%) | 4.7063 (0.60%) | 8.6699 (1.54%) |

Cell: geometric mean of the pair ratios (spread of the pairs, max - min, relative to the mean).
`*` within 1% of 1.0: reported as no measurable effect (rule 4). `!` pairs spread over more than 2%: unstable (rule 3).

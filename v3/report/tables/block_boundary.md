| Prefix tokens | Prompt tokens | Whole blocks in the prefix, tokens | Cached tokens per request, measured | Cache off tok/s | Cache on tok/s | Ratio on / off |
|---|---|---|---|---|---|---|
| 2047 | 2303 | 2032 | 2,032.0 | 273.6 | 758.1 | 2.7703 (0.11%) |
| 2048 | 2304 | 2048 | 2,048.0 | 273.4 | 767.0 | 2.8038 (0.51%) |
| 2049 | 2305 | 2048 | 2,048.0 | 273.1 | 763.1 | 2.7943 (0.10%) |
| 2064 | 2320 | 2064 | 2,064.0 | 271.5 | 763.8 | 2.8135 (0.32%) |

Concurrency 32. Cell: geometric mean of the pair ratios (spread of the pairs, max - min, relative to the mean).

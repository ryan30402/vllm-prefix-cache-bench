| Prefix | Conc. | Cache | Requests/s | Prompt tokens computed/s | Running (median) | Waiting (median) | KV usage max | GPU util. % | GPU power W | GPU J per 1k output tokens |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 128 | off | 14.03 | 3,591 | 116 | 2 | 0.11 | 100 | 294 | 164 |
| 0 | 128 | on | 14.01 | 3,588 | 116 | 0 | 0.10 | 100 | 293 | 164 |
| 256 | 128 | off | 8.86 | 4,538 | 116 | 3 | 0.17 | 100 | 299 | 263 |
| 256 | 128 | on | 13.64 | 3,492 | 116 | 0 | 0.10 | 100 | 299 | 171 |
| 1024 | 128 | off | 3.79 | 4,855 | 124 | 1 | 0.38 | 100 | 299 | 616 |
| 1024 | 128 | on | 12.43 | 3,183 | 113 | 2 | 0.11 | 100 | 297 | 186 |
| 2048 | 128 | off | 1.97 | 4,547 | 109 | 17 | 0.58 | 100 | 299 | 1,184 |
| 2048 | 128 | on | 11.09 | 2,840 | 116 | 0 | 0.11 | 100 | 299 | 211 |
| 4096 | 128 | off | 1.04 | 4,511 | 59 | 67 | 0.58 | 100 | 299 | 2,254 |
| 4096 | 128 | on | 9.00 | 2,303 | 116 | 0 | 0.11 | 100 | 294 | 256 |

Median of 3 runs. Running, waiting, GPU utilisation and power use only the samples taken while the server reported at least one running request.
Prompt tokens computed/s = requests/s x prompt length x (1 - cache hit rate). GPU J per 1k output tokens = GPU power / output tokens per second x 1000; board power of the GPU only, sampled every 2 s.

| Comparison | What differs | c=1, random-token | c=1, English | c=16, random-token | c=16, English |
|---|---|---|---|---|---|
| Cache off, two fresh servers | baseline | 24 of 24 | 12 of 12 | 23 of 24 | 12 of 12 |
| Cache on, two fresh servers | baseline | 24 of 24 | 12 of 12 | 20 of 24 | 7 of 12 |
| Cache off, same server asked twice | baseline | 24 of 24 | 12 of 12 | 24 of 24 | 12 of 12 |
| Cache on, same server asked twice | prefix reused vs whole prompt reused | 22 of 24 | 9 of 12 | 20 of 24 | 4 of 12 |
| Cache off vs on, prefix reused | cache | 24 of 24 | 4 of 12 | 23 of 24 | 3 of 12 |
| Cache off vs on, whole prompt reused | cache | 22 of 24 | 4 of 12 | 20 of 24 | 5 of 12 |
| Cache off, concurrency 1 vs 16 | batching | 22 of 24 | 5 of 12 |  |  |
| Cache on, concurrency 1 vs 16 | batching | 22 of 24 | 4 of 12 |  |  |

Cell: outputs with identical token ids, of the prompts compared. For the last rows the two columns are random-token and English prompts.

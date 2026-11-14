| Comparison | c=1, random-token | c=1, English | c=16, random-token | c=16, English |
|---|---|---|---|---|
| Cache off, two fresh servers | - | - | 1 of 1 | - |
| Cache on, two fresh servers | - | - | 4 of 4 | 3 of 5 |
| Cache off, same server asked twice | - | - | - | - |
| Cache on, same server asked twice | 2 of 2 | 1 of 3 | 4 of 4 | 2 of 8 |
| Cache off vs on, prefix reused | - | 2 of 8 | 1 of 1 | 4 of 9 |
| Cache off vs on, whole prompt reused | 2 of 2 | 2 of 8 | 4 of 4 | 3 of 7 |

Cell: of the differing outputs, those whose first difference is at or before the first end-of-text token. A client that stops at that token sees only these. `-`: no output differs.

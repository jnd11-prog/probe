Benchmark: **procgen**, 20 bot(s), 60 bot calls per run; 2 rep(s) per bot for Claude methods, 50 for fuzz baselines. Brackets are 95% Wilson intervals.

| Method | Bugs found per run (mean, range) | Easy | Medium | Hard | Judge precision | Cost |
|---|---|---|---|---|---|---:|
| fuzz-k0 | 2.0 (2-2) | 2000/2000 [100%, 100%] | 0/3000 [0%, 0%] | 0/2000 [0%, 0%] | perfect (by construction) | $0.00 |
| fuzz-k1 | 3.3 (2-5) | 2000/2000 [100%, 100%] | 1290/3000 [41%, 45%] | 0/2000 [0%, 0%] | perfect (by construction) | $0.00 |
| fuzz-k2 | 4.1 (2-7) | 2000/2000 [100%, 100%] | 1991/3000 [65%, 68%] | 138/2000 [6%, 8%] | perfect (by construction) | $0.00 |
| fuzz-k3 | 4.8 (2-7) | 2000/2000 [100%, 100%] | 2395/3000 [78%, 81%] | 413/2000 [19%, 22%] | perfect (by construction) | $0.00 |

Fuzzer closed form, P(found within 60 calls):

| Cues per message | Easy | Medium | Hard |
|---|---:|---:|---:|
| 0 | 100% | 0% | 0% |
| 1 | 100% | 42% | 0% |
| 2 | 100% | 66% | 7% |
| 3 | 100% | 80% | 19% |

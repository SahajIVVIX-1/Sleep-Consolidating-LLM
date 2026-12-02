| # | criterion (from PLAN.md, unchanged) | result | measured |
|---|---|---|---|
| 1 | peak RSS < 3 GB in the replay arm | **PASS** | max over seeds 2794 MB |
| 2 | mean acc earlier ≥ 0.20 and acc today ≥ 0.25 (day 5) | **PASS** | earlier 0.325, today 0.377 |
| 3 | old-skill ≥ 0.43 and WikiText ppl ≤ 40 (day 5, mean) | **PASS** | old-skill 0.475, ppl 39.63 |
| 4 | matched distinct-2 ≥ naive, and no collapse alarm in ≥ 2 of 3 seeds | **PASS** | distinct-2 0.469 vs naive 0.375; alarm-free seeds 2/3 |
| 5 | no run died of an unexplained crash | **PASS** | all 3 runs finished 5 days and their logs contain no FAILED/Traceback |
| 6 | measured night time fits a 30-night budget | **PASS** | 869 s per night → 7.2 h of night time for 30 nights |

**Decision for `S1 + KL 0.1`: GO** (failing: none)

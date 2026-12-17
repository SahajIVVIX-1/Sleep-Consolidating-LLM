# 30 days: naive vs S1 + KL 0.2 (seed 0, same world, notes, config and evaluation; only the arm differs)
Generated from results/phase4/day30_naive/metrics.csv and results/phase4/day30_kl02/metrics.csv. 'alarms' = collapse alarms raised up to and including that day (they only trigger an action in the regulariser arm).

| day | arm | today | earlier days | old-skill | WikiText ppl | matched distinct-2 | alarms to date | dreams that night |
|---|---|---|---|---|---|---|---|---|
| 5 | naive | 0.242 | 0.057 | 0.385 | 47.4 | 0.343 | 1 | 110 |
| 5 | S1 + KL 0.2 | 0.409 | 0.319 | 0.460 | 37.2 | 0.460 | 0 | 192 |
| 10 | naive | 0.050 | 0.034 | 0.380 | 56.9 | 0.272 | 6 | 46 |
| 10 | S1 + KL 0.2 | 0.540 | 0.410 | 0.490 | 43.5 | 0.477 | 1 | 300 |
| 20 | naive | 0.020 | 0.033 | 0.340 | 195.7 | 0.159 | 16 | 53 |
| 20 | S1 + KL 0.2 | 0.540 | 0.324 | 0.475 | 46.3 | 0.454 | 2 | 294 |
| 30 | naive | 0.000 | 0.024 | 0.315 | 290.8 | 0.151 | 26 | 50 |
| 30 | S1 + KL 0.2 | 0.619 | 0.288 | 0.460 | 49.4 | 0.472 | 4 | 252 |

Base model: old-skill 0.460, WikiText-2 perplexity 26.6.
Naive: perplexity first above 60 on day 9, above 100 on day 18; fewest dreams in one night 9 (day 9).
Mean over days 21-30: today 0.014 (naive) vs 0.593; earlier days 0.027 vs 0.304.
Night time over 30 days: 1.4 h (naive) vs 13.3 h.

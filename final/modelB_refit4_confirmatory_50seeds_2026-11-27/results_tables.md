# Model B (B_refit4) results: 30 complete seeds (32000-32029), 210 episodes

Density 0.05, horizon 1600. Complete seeds in this snapshot: 30 of 50. Episodes on disk: 213 (partly finished seeds are not used).
Energy is ESTIMATED (positive-traction work, flat road, no regeneration), not measured.

## All episodes

| Condition | n | Success % [95% CI] | Crash % | Off-road % | Timeout % | Route | Mean speed (m/s) | Max speed (m/s) | Wh/km | Wh/km (successful only) | Wh/episode | Hard-brake events | Mean caution |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| clear | 30 | 57 [39-73] | 13 | 0 | 30 | 0.77 | 5.79 | 8.35 | 116.5 | 96.9 | 28.1 | 5.7 | 0.00 |
| fog 0.3 | 30 | 80 [63-90] | 13 | 0 | 7 | 0.90 | 6.75 | 7.73 | 92.6 | 83.1 | 26.8 | 4.0 | 0.31 |
| fog 0.6 | 30 | 87 [70-95] | 13 | 0 | 0 | 0.95 | 6.47 | 6.81 | 71.7 | 67.9 | 23.0 | 2.6 | 0.60 |
| fog 1.0 | 30 | 90 [74-97] | 10 | 0 | 0 | 0.96 | 5.48 | 5.65 | 56.4 | 54.6 | 18.3 | 1.8 | 0.99 |
| rain 0.3 | 30 | 73 [56-86] | 10 | 0 | 17 | 0.85 | 6.35 | 8.33 | 114.8 | 102.3 | 31.5 | 6.1 | 0.16 |
| rain 0.6 | 30 | 90 [74-97] | 10 | 0 | 0 | 0.96 | 6.51 | 7.02 | 76.6 | 73.5 | 24.7 | 3.1 | 0.59 |
| rain 1.0 | 30 | 90 [74-97] | 10 | 0 | 0 | 0.96 | 5.48 | 5.73 | 57.8 | 56.3 | 18.8 | 1.6 | 0.99 |

## Speed adaptation against clear weather, same seed

Mean speed uses only seeds where BOTH the clear and the weather episode succeeded (removes stalls and crashes). This filter was chosen after seeing the data (post hoc) and must be reported as such.
Max speed is given on the same pairs and on all seeds. p = two-sided Wilcoxon signed-rank, uncorrected, descriptive.

| Condition vs clear | Both-success pairs | Mean speed clear -> weather | Change | Lower in | p | Max speed clear -> weather (pairs) | Change | Max speed change, all seeds |
|---|---|---|---|---|---|---|---|---|
| fog 0.3 | 17 | 7.86 -> 7.19 | -8% | 17/17 | 1.5e-05 | 8.37 -> 7.70 | -8% | -7% |
| fog 0.6 | 16 | 7.86 -> 6.50 | -17% | 16/16 | 3.1e-05 | 8.37 -> 6.83 | -18% | -18% |
| fog 1.0 | 15 | 7.85 -> 5.49 | -30% | 15/15 | 6.1e-05 | 8.37 -> 5.65 | -32% | -32% |
| rain 0.3 | 17 | 7.86 -> 7.48 | -5% | 17/17 | 1.5e-05 | 8.37 -> 8.34 | -0% | -0% |
| rain 0.6 | 16 | 7.86 -> 6.52 | -17% | 16/16 | 3.1e-05 | 8.37 -> 6.98 | -17% | -16% |
| rain 1.0 | 15 | 7.85 -> 5.48 | -30% | 15/15 | 6.1e-05 | 8.37 -> 5.72 | -32% | -31% |

# Model B (B_refit4) results: 50 complete seeds (32000-32049), 350 episodes

Density 0.05, horizon 1600. Complete seeds in this snapshot: 50 of 50. Episodes on disk: 350 (partly finished seeds are not used).
Energy is ESTIMATED (positive-traction work, flat road, no regeneration), not measured.

## All episodes

| Condition | n | Success % [95% CI] | Crash % | Off-road % | Timeout % | Route | Mean speed (m/s) | Max speed (m/s) | Wh/km | Wh/km (successful only) | Wh/episode | Hard-brake events | Mean caution |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| clear | 50 | 64 [50-76] | 10 | 0 | 26 | 0.79 | 6.06 | 8.35 | 115.3 | 92.0 | 27.9 | 5.0 | 0.00 |
| fog 0.3 | 50 | 82 [69-90] | 10 | 0 | 8 | 0.90 | 6.68 | 7.70 | 89.7 | 80.0 | 26.2 | 3.6 | 0.31 |
| fog 0.6 | 50 | 92 [81-97] | 8 | 0 | 0 | 0.97 | 6.48 | 6.81 | 69.1 | 66.7 | 23.0 | 2.3 | 0.60 |
| fog 1.0 | 50 | 94 [84-98] | 6 | 0 | 0 | 0.97 | 5.48 | 5.64 | 55.2 | 54.1 | 18.6 | 1.6 | 0.99 |
| rain 0.3 | 50 | 80 [67-89] | 8 | 0 | 12 | 0.88 | 6.68 | 8.33 | 111.0 | 99.4 | 32.1 | 5.8 | 0.16 |
| rain 0.6 | 50 | 94 [84-98] | 6 | 0 | 0 | 0.97 | 6.51 | 7.02 | 74.3 | 72.3 | 24.8 | 2.9 | 0.59 |
| rain 1.0 | 50 | 94 [84-98] | 6 | 0 | 0 | 0.97 | 5.48 | 5.72 | 56.6 | 55.7 | 19.0 | 1.6 | 0.99 |

## Speed adaptation against clear weather, same seed

Mean speed uses only seeds where BOTH the clear and the weather episode succeeded (removes stalls and crashes). This filter was chosen after seeing the data (post hoc) and must be reported as such.
Max speed is given on the same pairs and on all seeds. p = two-sided Wilcoxon signed-rank, uncorrected, descriptive.

| Condition vs clear | Both-success pairs | Mean speed clear -> weather | Change | Lower in | p | Max speed clear -> weather (pairs) | Change | Max speed change, all seeds |
|---|---|---|---|---|---|---|---|---|
| fog 0.3 | 31 | 7.91 -> 7.21 | -9% | 31/31 | 9.3e-10 | 8.38 -> 7.68 | -8% | -8% |
| fog 0.6 | 31 | 7.90 -> 6.49 | -18% | 31/31 | 9.3e-10 | 8.38 -> 6.82 | -19% | -18% |
| fog 1.0 | 30 | 7.90 -> 5.49 | -31% | 30/30 | 1.9e-09 | 8.38 -> 5.64 | -33% | -32% |
| rain 0.3 | 32 | 7.90 -> 7.53 | -5% | 32/32 | 4.7e-10 | 8.38 -> 8.35 | -0% | -0% |
| rain 0.6 | 31 | 7.90 -> 6.52 | -18% | 31/31 | 9.3e-10 | 8.38 -> 7.01 | -16% | -16% |
| rain 1.0 | 30 | 7.90 -> 5.48 | -31% | 30/30 | 1.9e-09 | 8.38 -> 5.71 | -32% | -32% |

## Energy, hard braking and trip time against clear weather, same seed

Only seeds where BOTH the clear and the weather episode succeeded (post-hoc filter, as above). Change of the pair means; p = two-sided Wilcoxon signed-rank, uncorrected, descriptive.

| Condition vs clear | Both-success pairs | Energy per trip (Wh) | Wh/km | Hard brakes per km | Trip time (s) |
|---|---|---|---|---|---|
| fog 0.3 | 31 | 30.8 -> 25.7 (-16%, p=1.2e-06) | 91.2 -> 76.6 (-16%, p=8.4e-07) | 11.9 -> 7.9 (-33%, p=1.2e-02) | 43.3 -> 47.4 (+10%, p=1.2e-06) |
| fog 0.6 | 31 | 31.4 -> 21.8 (-31%, p=9.3e-10) | 91.6 -> 64.3 (-30%, p=9.3e-10) | 12.2 -> 4.6 (-62%, p=8.5e-06) | 43.9 -> 53.4 (+22%, p=1.2e-06) |
| fog 1.0 | 30 | 31.6 -> 17.9 (-43%, p=1.9e-09) | 91.8 -> 52.4 (-43%, p=1.9e-09) | 12.3 -> 3.8 (-69%, p=9.8e-06) | 44.0 -> 63.2 (+44%, p=1.7e-06) |
| rain 0.3 | 32 | 31.3 -> 32.2 (+3%, p=4.5e-02) | 92.0 -> 95.1 (+3%, p=2.7e-02) | 12.4 -> 12.3 (-1%, p=8.8e-01) | 43.6 -> 45.7 (+5%, p=7.8e-07) |
| rain 0.6 | 31 | 31.4 -> 23.7 (-25%, p=9.3e-10) | 91.6 -> 69.6 (-24%, p=9.3e-10) | 12.2 -> 6.9 (-43%, p=1.6e-03) | 43.9 -> 53.2 (+21%, p=1.2e-06) |
| rain 1.0 | 30 | 31.6 -> 18.4 (-42%, p=1.9e-09) | 91.8 -> 54.0 (-41%, p=1.9e-09) | 12.3 -> 3.5 (-71%, p=1.3e-05) | 44.0 -> 63.3 (+44%, p=1.7e-06) |

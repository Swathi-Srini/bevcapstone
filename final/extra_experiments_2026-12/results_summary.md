# Extra experiments: results

Seeds 32000-32049, paired with DAgger on (condition, seed). McNemar is exact; Holm adjustment is over the 7 conditions.
The pooled p is unadjusted and treats seeds repeated across conditions as independent: read it as descriptive.
New runs were made on a different machine from the DAgger rows (see README). Success is not a safety claim.

## Experiment 1: fixed caution

| model | condition | n | success % [95% CI] | coll / off / timeout | speed m/s | Wh/km all | Wh/km success | hard brakes | McNemar p (Holm) |
|---|---|---|---|---|---|---|---|---|---|
| DAgger (estimated c) | clear:0.0 | 50 | 64.0 [50.1, 75.9] | 5 / 0 / 13 | 6.06 | 115.3 | 92.0 | 4.96 |  |
| DAgger (estimated c) | fog:0.3 | 50 | 82.0 [69.2, 90.2] | 5 / 0 / 4 | 6.68 | 89.7 | 80.0 | 3.58 |  |
| DAgger (estimated c) | fog:0.6 | 50 | 92.0 [81.2, 96.8] | 4 / 0 / 0 | 6.48 | 69.1 | 66.7 | 2.34 |  |
| DAgger (estimated c) | fog:1.0 | 50 | 94.0 [83.8, 97.9] | 3 / 0 / 0 | 5.48 | 55.2 | 54.1 | 1.60 |  |
| DAgger (estimated c) | rain:0.3 | 50 | 80.0 [67.0, 88.8] | 4 / 0 / 6 | 6.68 | 111.0 | 99.4 | 5.80 |  |
| DAgger (estimated c) | rain:0.6 | 50 | 94.0 [83.8, 97.9] | 3 / 0 / 0 | 6.51 | 74.3 | 72.3 | 2.88 |  |
| DAgger (estimated c) | rain:1.0 | 50 | 94.0 [83.8, 97.9] | 3 / 0 / 0 | 5.48 | 56.6 | 55.7 | 1.56 |  |
| DAgger (estimated c) | pooled | 350 | 85.7 [81.7, 89.0] | 27 / 0 / 23 | 6.20 | 81.6 | 72.8 | 3.25 |  |
| Fixed c=0.5 | clear:0.0 | 10 **(<40)** | 80.0 [49.0, 94.3] | 1 / 0 / 1 | 6.19 | 81.6 | 75.4 | 3.30 | 1.000 |
| Fixed c=0.5 | fog:0.3 | 10 **(<40)** | 80.0 [49.0, 94.3] | 1 / 0 / 1 | 6.19 | 81.2 | 74.9 | 3.30 | 1.000 |
| Fixed c=0.5 | fog:0.6 | 10 **(<40)** | 80.0 [49.0, 94.3] | 1 / 0 / 1 | 6.19 | 81.2 | 75.0 | 3.20 | 1.000 |
| Fixed c=0.5 | fog:1.0 | 10 **(<40)** | 80.0 [49.0, 94.3] | 1 / 0 / 1 | 6.19 | 80.5 | 74.1 | 3.10 | 1.000 |
| Fixed c=0.5 | rain:0.3 | 10 **(<40)** | 80.0 [49.0, 94.3] | 1 / 0 / 1 | 6.19 | 81.0 | 74.5 | 3.00 | 1.000 |
| Fixed c=0.5 | rain:0.6 | 10 **(<40)** | 80.0 [49.0, 94.3] | 1 / 0 / 1 | 6.19 | 82.3 | 74.9 | 3.20 | 1.000 |
| Fixed c=0.5 | rain:1.0 | 10 **(<40)** | 80.0 [49.0, 94.3] | 1 / 0 / 1 | 6.19 | 82.6 | 74.3 | 3.20 | 1.000 |
| Fixed c=0.5 | pooled | 70 | 80.0 [69.2, 87.7] | 7 / 0 / 7 | 6.19 | 81.5 | 74.7 | 3.19 | 0.754 (unadj.) |

## Experiment 2: IDM baseline

| model | condition | n | success % [95% CI] | coll / off / timeout | speed m/s | Wh/km all | Wh/km success | hard brakes | McNemar p (Holm) |
|---|---|---|---|---|---|---|---|---|---|
| DAgger (estimated c) | clear:0.0 | 50 | 64.0 [50.1, 75.9] | 5 / 0 / 13 | 6.06 | 115.3 | 92.0 | 4.96 |  |
| DAgger (estimated c) | fog:0.3 | 50 | 82.0 [69.2, 90.2] | 5 / 0 / 4 | 6.68 | 89.7 | 80.0 | 3.58 |  |
| DAgger (estimated c) | fog:0.6 | 50 | 92.0 [81.2, 96.8] | 4 / 0 / 0 | 6.48 | 69.1 | 66.7 | 2.34 |  |
| DAgger (estimated c) | fog:1.0 | 50 | 94.0 [83.8, 97.9] | 3 / 0 / 0 | 5.48 | 55.2 | 54.1 | 1.60 |  |
| DAgger (estimated c) | rain:0.3 | 50 | 80.0 [67.0, 88.8] | 4 / 0 / 6 | 6.68 | 111.0 | 99.4 | 5.80 |  |
| DAgger (estimated c) | rain:0.6 | 50 | 94.0 [83.8, 97.9] | 3 / 0 / 0 | 6.51 | 74.3 | 72.3 | 2.88 |  |
| DAgger (estimated c) | rain:1.0 | 50 | 94.0 [83.8, 97.9] | 3 / 0 / 0 | 5.48 | 56.6 | 55.7 | 1.56 |  |
| DAgger (estimated c) | pooled | 350 | 85.7 [81.7, 89.0] | 27 / 0 / 23 | 6.20 | 81.6 | 72.8 | 3.25 |  |
| IDM capped (privileged) | clear:0.0 | 50 | 96.0 [86.5, 98.9] | 2 / 0 / 0 | 7.54 | 74.9 | 71.4 | 0.44 | 0.000 |
| IDM capped (privileged) | fog:0.3 | 50 | 98.0 [89.5, 99.6] | 1 / 0 / 0 | 6.94 | 64.0 | 63.6 | 0.34 | 0.039 |
| IDM capped (privileged) | fog:0.6 | 50 | 92.0 [81.2, 96.8] | 4 / 0 / 0 | 6.29 | 56.9 | 55.6 | 0.18 | 1.000 |
| IDM capped (privileged) | fog:1.0 | 50 | 96.0 [86.5, 98.9] | 2 / 0 / 0 | 5.37 | 48.1 | 48.0 | 0.20 | 1.000 |
| IDM capped (privileged) | rain:0.3 | 50 | 98.0 [89.5, 99.6] | 1 / 0 / 0 | 7.18 | 78.1 | 75.2 | 0.90 | 0.023 |
| IDM capped (privileged) | rain:0.6 | 50 | 94.0 [83.8, 97.9] | 3 / 0 / 0 | 6.31 | 58.8 | 57.6 | 0.20 | 1.000 |
| IDM capped (privileged) | rain:1.0 | 50 | 96.0 [86.5, 98.9] | 2 / 0 / 0 | 5.37 | 48.7 | 48.6 | 0.18 | 1.000 |
| IDM capped (privileged) | pooled | 350 | 95.7 [93.1, 97.4] | 15 / 0 / 0 | 6.43 | 61.3 | 60.1 | 0.35 | 0.000 (unadj.) |
| IDM no cap (privileged) | clear:0.0 | 50 | 96.0 [86.5, 98.9] | 2 / 0 / 0 | 7.55 | 74.9 | 71.4 | 0.64 | 0.000 |
| IDM no cap (privileged) | fog:0.3 | 50 | 96.0 [86.5, 98.9] | 2 / 0 / 0 | 7.55 | 74.9 | 71.4 | 0.64 | 0.195 |
| IDM no cap (privileged) | fog:0.6 | 50 | 96.0 [86.5, 98.9] | 2 / 0 / 0 | 7.55 | 74.9 | 71.4 | 0.64 | 1.000 |
| IDM no cap (privileged) | fog:1.0 | 50 | 96.0 [86.5, 98.9] | 2 / 0 / 0 | 7.55 | 74.9 | 71.4 | 0.64 | 1.000 |
| IDM no cap (privileged) | rain:0.3 | 50 | 96.0 [86.5, 98.9] | 2 / 0 / 0 | 7.55 | 74.9 | 71.4 | 0.64 | 0.047 |
| IDM no cap (privileged) | rain:0.6 | 50 | 96.0 [86.5, 98.9] | 2 / 0 / 0 | 7.55 | 74.9 | 71.4 | 0.64 | 1.000 |
| IDM no cap (privileged) | rain:1.0 | 50 | 96.0 [86.5, 98.9] | 2 / 0 / 0 | 7.55 | 74.9 | 71.4 | 0.64 | 1.000 |
| IDM no cap (privileged) | pooled | 350 | 96.0 [93.4, 97.6] | 14 / 0 / 0 | 7.55 | 74.9 | 71.4 | 0.64 | 0.000 (unadj.) |

## Experiment 3: oracle caution

| model | condition | n | success % [95% CI] | coll / off / timeout | speed m/s | Wh/km all | Wh/km success | hard brakes | McNemar p (Holm) |
|---|---|---|---|---|---|---|---|---|---|
| DAgger (estimated c) | clear:0.0 | 50 | 64.0 [50.1, 75.9] | 5 / 0 / 13 | 6.06 | 115.3 | 92.0 | 4.96 |  |
| DAgger (estimated c) | fog:0.3 | 50 | 82.0 [69.2, 90.2] | 5 / 0 / 4 | 6.68 | 89.7 | 80.0 | 3.58 |  |
| DAgger (estimated c) | fog:0.6 | 50 | 92.0 [81.2, 96.8] | 4 / 0 / 0 | 6.48 | 69.1 | 66.7 | 2.34 |  |
| DAgger (estimated c) | fog:1.0 | 50 | 94.0 [83.8, 97.9] | 3 / 0 / 0 | 5.48 | 55.2 | 54.1 | 1.60 |  |
| DAgger (estimated c) | rain:0.3 | 50 | 80.0 [67.0, 88.8] | 4 / 0 / 6 | 6.68 | 111.0 | 99.4 | 5.80 |  |
| DAgger (estimated c) | rain:0.6 | 50 | 94.0 [83.8, 97.9] | 3 / 0 / 0 | 6.51 | 74.3 | 72.3 | 2.88 |  |
| DAgger (estimated c) | rain:1.0 | 50 | 94.0 [83.8, 97.9] | 3 / 0 / 0 | 5.48 | 56.6 | 55.7 | 1.56 |  |
| DAgger (estimated c) | pooled | 350 | 85.7 [81.7, 89.0] | 27 / 0 / 23 | 6.20 | 81.6 | 72.8 | 3.25 |  |
| Oracle c | rain:0.3 | 50 | 80.0 [67.0, 88.8] | 5 / 0 / 5 | 6.60 | 86.7 | 80.0 | 3.98 | 1.000 |
| Oracle c | pooled | 50 | 80.0 [67.0, 88.8] | 5 / 0 / 5 | 6.60 | 86.7 | 80.0 | 3.98 | 1.000 (unadj.) |

## Experiment 4: PPO inside the DAgger evaluator (clear, rain 0.3)

| model | condition | n | success % [95% CI] | coll / off / timeout | speed m/s | Wh/km all | Wh/km success | hard brakes | McNemar p (Holm) |
|---|---|---|---|---|---|---|---|---|---|
| DAgger (estimated c) | clear:0.0 | 50 | 64.0 [50.1, 75.9] | 5 / 0 / 13 | 6.06 | 115.3 | 92.0 | 4.96 |  |
| DAgger (estimated c) | fog:0.3 | 50 | 82.0 [69.2, 90.2] | 5 / 0 / 4 | 6.68 | 89.7 | 80.0 | 3.58 |  |
| DAgger (estimated c) | fog:0.6 | 50 | 92.0 [81.2, 96.8] | 4 / 0 / 0 | 6.48 | 69.1 | 66.7 | 2.34 |  |
| DAgger (estimated c) | fog:1.0 | 50 | 94.0 [83.8, 97.9] | 3 / 0 / 0 | 5.48 | 55.2 | 54.1 | 1.60 |  |
| DAgger (estimated c) | rain:0.3 | 50 | 80.0 [67.0, 88.8] | 4 / 0 / 6 | 6.68 | 111.0 | 99.4 | 5.80 |  |
| DAgger (estimated c) | rain:0.6 | 50 | 94.0 [83.8, 97.9] | 3 / 0 / 0 | 6.51 | 74.3 | 72.3 | 2.88 |  |
| DAgger (estimated c) | rain:1.0 | 50 | 94.0 [83.8, 97.9] | 3 / 0 / 0 | 5.48 | 56.6 | 55.7 | 1.56 |  |
| DAgger (estimated c) | pooled | 350 | 85.7 [81.7, 89.0] | 27 / 0 / 23 | 6.20 | 81.6 | 72.8 | 3.25 |  |
| PPO in DAgger harness | clear:0.0 | 50 | 88.0 [76.2, 94.4] | 6 / 0 / 0 | 8.01 | 91.8 | 87.4 | 2.02 | 0.003 |
| PPO in DAgger harness | rain:0.3 | 50 | 94.0 [83.8, 97.9] | 3 / 0 / 0 | 7.61 | 94.1 | 90.7 | 2.42 | 0.094 |
| PPO in DAgger harness | pooled | 100 | 91.0 [83.8, 95.2] | 9 / 0 / 0 | 7.81 | 93.0 | 89.1 | 2.22 | 0.000 (unadj.) |

## Reference: new PPO

| model | condition | n | success % [95% CI] | coll / off / timeout | speed m/s | Wh/km all | Wh/km success | hard brakes | McNemar p (Holm) |
|---|---|---|---|---|---|---|---|---|---|
| DAgger (estimated c) | clear:0.0 | 50 | 64.0 [50.1, 75.9] | 5 / 0 / 13 | 6.06 | 115.3 | 92.0 | 4.96 |  |
| DAgger (estimated c) | fog:0.3 | 50 | 82.0 [69.2, 90.2] | 5 / 0 / 4 | 6.68 | 89.7 | 80.0 | 3.58 |  |
| DAgger (estimated c) | fog:0.6 | 50 | 92.0 [81.2, 96.8] | 4 / 0 / 0 | 6.48 | 69.1 | 66.7 | 2.34 |  |
| DAgger (estimated c) | fog:1.0 | 50 | 94.0 [83.8, 97.9] | 3 / 0 / 0 | 5.48 | 55.2 | 54.1 | 1.60 |  |
| DAgger (estimated c) | rain:0.3 | 50 | 80.0 [67.0, 88.8] | 4 / 0 / 6 | 6.68 | 111.0 | 99.4 | 5.80 |  |
| DAgger (estimated c) | rain:0.6 | 50 | 94.0 [83.8, 97.9] | 3 / 0 / 0 | 6.51 | 74.3 | 72.3 | 2.88 |  |
| DAgger (estimated c) | rain:1.0 | 50 | 94.0 [83.8, 97.9] | 3 / 0 / 0 | 5.48 | 56.6 | 55.7 | 1.56 |  |
| DAgger (estimated c) | pooled | 350 | 85.7 [81.7, 89.0] | 27 / 0 / 23 | 6.20 | 81.6 | 72.8 | 3.25 |  |
| New PPO rs001 (other harness) | clear:0.0 | 50 | 88.0 [76.2, 94.4] | 6 / 0 / 0 | 8.01 | 91.8 | 87.2 | 2.14 | 0.003 |
| New PPO rs001 (other harness) | fog:0.3 | 50 | 90.0 [78.6, 95.7] | 5 / 0 / 0 | 7.26 | 80.9 | 76.8 | 1.48 | 0.625 |
| New PPO rs001 (other harness) | fog:0.6 | 50 | 92.0 [81.2, 96.8] | 4 / 0 / 0 | 6.48 | 69.3 | 67.6 | 0.98 | 1.000 |
| New PPO rs001 (other harness) | fog:1.0 | 50 | 96.0 [86.5, 98.9] | 2 / 0 / 0 | 5.50 | 58.2 | 57.4 | 0.86 | 1.000 |
| New PPO rs001 (other harness) | rain:0.3 | 50 | 94.0 [83.8, 97.9] | 3 / 0 / 0 | 7.61 | 94.3 | 90.9 | 2.50 | 0.094 |
| New PPO rs001 (other harness) | rain:0.6 | 50 | 94.0 [83.8, 97.9] | 3 / 0 / 0 | 6.52 | 72.7 | 71.1 | 1.08 | 1.000 |
| New PPO rs001 (other harness) | rain:1.0 | 50 | 96.0 [86.5, 98.9] | 2 / 0 / 0 | 5.49 | 59.0 | 58.1 | 0.84 | 1.000 |
| New PPO rs001 (other harness) | pooled | 350 | 92.9 [89.7, 95.1] | 25 / 0 / 0 | 6.70 | 75.2 | 72.5 | 1.41 | 0.000 (unadj.) |

## PPO inside the DAgger evaluator: paired comparisons

Same seeds; 'diff' = PPO-in-DAgger-harness minus the other model, means over all episodes of the shared seeds. McNemar exact, unadjusted (2 conditions).
Caveat: the PPO was trained in the other script's environment, so it runs slightly outside its training conditions here.

| condition | vs | pairs | other-only / PPO-harness-only successes | McNemar p | success % (PPO harness vs other) | speed diff | Wh/km diff | hard brakes diff |
|---|---|---|---|---|---|---|---|---|
| clear:0.0 | DAgger | 50 | 0 / 12 | 0.000 | 88.0 vs 64.0 | +1.95 | -23.4 | -2.94 |
| clear:0.0 | PPO other harness | 50 | 0 / 0 | 1.000 | 88.0 vs 88.0 | +0.00 | +0.1 | -0.12 |
| rain:0.3 | DAgger | 50 | 0 / 7 | 0.016 | 94.0 vs 80.0 | +0.93 | -16.9 | -3.38 |
| rain:0.3 | PPO other harness | 50 | 0 / 0 | 1.000 | 94.0 vs 94.0 | -0.00 | -0.2 | -0.08 |
| pooled | DAgger | 100 | 0 / 19 | 0.000 | 91.0 vs 72.0 | +1.44 | -20.2 | -3.16 |
| pooled | PPO other harness | 100 | 0 / 0 | 1.000 | 91.0 vs 91.0 | -0.00 | -0.0 | -0.10 |

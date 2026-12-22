# Audit of paper numbers (recomputed from raw CSVs)

Seeds 32000-32049. Speed and Wh/km are means over ALL episodes (including crashes and time-outs). 'pooled' = all conditions the model has (IDM no cap is 50 runs copied to 7 conditions, so its pooled n is 7x inflated; Oracle has rain 0.3 only; Fixed c=0.5 may be partial).
Sources: DAgger = final/modelB_refit4_confirmatory_50seeds_2026-11-27; PPO = bev_policy/outputs/ppo_v4_rs001_* (dagger_ppo.py harness); IDM/oracle/fixed caution/PPO-in-DAgger-harness = their folders under bev_policy/outputs.

### DAgger

| condition | n | success % [Wilson 95% CI] | coll / off-road / timeout | speed m/s | Wh/km | hard brakes / ep |
|---|---|---|---|---|---|---|
| clear:0.0 | 50 | 64.0 [50.1, 75.9] | 5 / 0 / 13 | 6.06 | 115.3 | 4.96 |
| fog:0.3 | 50 | 82.0 [69.2, 90.2] | 5 / 0 / 4 | 6.68 | 89.7 | 3.58 |
| fog:0.6 | 50 | 92.0 [81.2, 96.8] | 4 / 0 / 0 | 6.48 | 69.1 | 2.34 |
| fog:1.0 | 50 | 94.0 [83.8, 97.9] | 3 / 0 / 0 | 5.48 | 55.2 | 1.60 |
| rain:0.3 | 50 | 80.0 [67.0, 88.8] | 4 / 0 / 6 | 6.68 | 111.0 | 5.80 |
| rain:0.6 | 50 | 94.0 [83.8, 97.9] | 3 / 0 / 0 | 6.51 | 74.3 | 2.88 |
| rain:1.0 | 50 | 94.0 [83.8, 97.9] | 3 / 0 / 0 | 5.48 | 56.6 | 1.56 |
| pooled | 350 | 85.7 [81.7, 89.0] | 27 / 0 / 23 | 6.20 | 81.6 | 3.25 |

### PPO (dagger_ppo.py)

| condition | n | success % [Wilson 95% CI] | coll / off-road / timeout | speed m/s | Wh/km | hard brakes / ep |
|---|---|---|---|---|---|---|
| clear:0.0 | 50 | 88.0 [76.2, 94.4] | 6 / 0 / 0 | 8.01 | 91.8 | 2.14 |
| fog:0.3 | 50 | 90.0 [78.6, 95.7] | 5 / 0 / 0 | 7.26 | 80.9 | 1.48 |
| fog:0.6 | 50 | 92.0 [81.2, 96.8] | 4 / 0 / 0 | 6.48 | 69.3 | 0.98 |
| fog:1.0 | 50 | 96.0 [86.5, 98.9] | 2 / 0 / 0 | 5.50 | 58.2 | 0.86 |
| rain:0.3 | 50 | 94.0 [83.8, 97.9] | 3 / 0 / 0 | 7.61 | 94.3 | 2.50 |
| rain:0.6 | 50 | 94.0 [83.8, 97.9] | 3 / 0 / 0 | 6.52 | 72.7 | 1.08 |
| rain:1.0 | 50 | 96.0 [86.5, 98.9] | 2 / 0 / 0 | 5.49 | 59.0 | 0.84 |
| pooled | 350 | 92.9 [89.7, 95.1] | 25 / 0 / 0 | 6.70 | 75.2 | 1.41 |

### IDM capped

| condition | n | success % [Wilson 95% CI] | coll / off-road / timeout | speed m/s | Wh/km | hard brakes / ep |
|---|---|---|---|---|---|---|
| clear:0.0 | 50 | 96.0 [86.5, 98.9] | 2 / 0 / 0 | 7.54 | 74.9 | 0.44 |
| fog:0.3 | 50 | 98.0 [89.5, 99.6] | 1 / 0 / 0 | 6.94 | 64.0 | 0.34 |
| fog:0.6 | 50 | 92.0 [81.2, 96.8] | 4 / 0 / 0 | 6.29 | 56.9 | 0.18 |
| fog:1.0 | 50 | 96.0 [86.5, 98.9] | 2 / 0 / 0 | 5.37 | 48.1 | 0.20 |
| rain:0.3 | 50 | 98.0 [89.5, 99.6] | 1 / 0 / 0 | 7.18 | 78.1 | 0.90 |
| rain:0.6 | 50 | 94.0 [83.8, 97.9] | 3 / 0 / 0 | 6.31 | 58.8 | 0.20 |
| rain:1.0 | 50 | 96.0 [86.5, 98.9] | 2 / 0 / 0 | 5.37 | 48.7 | 0.18 |
| pooled | 350 | 95.7 [93.1, 97.4] | 15 / 0 / 0 | 6.43 | 61.3 | 0.35 |

### IDM no cap

| condition | n | success % [Wilson 95% CI] | coll / off-road / timeout | speed m/s | Wh/km | hard brakes / ep |
|---|---|---|---|---|---|---|
| clear:0.0 | 50 | 96.0 [86.5, 98.9] | 2 / 0 / 0 | 7.55 | 74.9 | 0.64 |
| fog:0.3 | 50 | 96.0 [86.5, 98.9] | 2 / 0 / 0 | 7.55 | 74.9 | 0.64 |
| fog:0.6 | 50 | 96.0 [86.5, 98.9] | 2 / 0 / 0 | 7.55 | 74.9 | 0.64 |
| fog:1.0 | 50 | 96.0 [86.5, 98.9] | 2 / 0 / 0 | 7.55 | 74.9 | 0.64 |
| rain:0.3 | 50 | 96.0 [86.5, 98.9] | 2 / 0 / 0 | 7.55 | 74.9 | 0.64 |
| rain:0.6 | 50 | 96.0 [86.5, 98.9] | 2 / 0 / 0 | 7.55 | 74.9 | 0.64 |
| rain:1.0 | 50 | 96.0 [86.5, 98.9] | 2 / 0 / 0 | 7.55 | 74.9 | 0.64 |
| pooled | 350 | 96.0 [93.4, 97.6] | 14 / 0 / 0 | 7.55 | 74.9 | 0.64 |

### Oracle c

| condition | n | success % [Wilson 95% CI] | coll / off-road / timeout | speed m/s | Wh/km | hard brakes / ep |
|---|---|---|---|---|---|---|
| rain:0.3 | 50 | 80.0 [67.0, 88.8] | 5 / 0 / 5 | 6.60 | 86.7 | 3.98 |
| pooled | 50 | 80.0 [67.0, 88.8] | 5 / 0 / 5 | 6.60 | 86.7 | 3.98 |

### Fixed c=0.5

| condition | n | success % [Wilson 95% CI] | coll / off-road / timeout | speed m/s | Wh/km | hard brakes / ep |
|---|---|---|---|---|---|---|
| clear:0.0 | 10 | 80.0 [49.0, 94.3] | 1 / 0 / 1 | 6.19 | 81.6 | 3.30 |
| fog:0.3 | 10 | 80.0 [49.0, 94.3] | 1 / 0 / 1 | 6.19 | 81.2 | 3.30 |
| fog:0.6 | 10 | 80.0 [49.0, 94.3] | 1 / 0 / 1 | 6.19 | 81.2 | 3.20 |
| fog:1.0 | 10 | 80.0 [49.0, 94.3] | 1 / 0 / 1 | 6.19 | 80.5 | 3.10 |
| rain:0.3 | 10 | 80.0 [49.0, 94.3] | 1 / 0 / 1 | 6.19 | 81.0 | 3.00 |
| rain:0.6 | 10 | 80.0 [49.0, 94.3] | 1 / 0 / 1 | 6.19 | 82.3 | 3.20 |
| rain:1.0 | 10 | 80.0 [49.0, 94.3] | 1 / 0 / 1 | 6.19 | 82.6 | 3.20 |
| pooled | 70 | 80.0 [69.2, 87.7] | 7 / 0 / 7 | 6.19 | 81.5 | 3.19 |

### BC (clear, fixed cam)

| condition | n | success % [Wilson 95% CI] | coll / off-road / timeout | speed m/s | Wh/km | hard brakes / ep |
|---|---|---|---|---|---|---|
| clear:0.0 | 50 | 44.0 [31.2, 57.7] | 4 / 24 / 0 | 7.90 | 132.2 | - |
| fog:0.3 | 50 | 32.0 [20.8, 45.8] | 5 / 29 / 0 | 7.93 | 139.3 | - |
| fog:0.6 | 50 | 36.0 [24.1, 49.9] | 4 / 28 / 0 | 7.99 | 139.6 | - |
| fog:1.0 | 50 | 36.0 [24.1, 49.9] | 5 / 27 / 0 | 8.03 | 138.2 | - |
| rain:0.3 | 50 | 44.0 [31.2, 57.7] | 4 / 24 / 0 | 7.92 | 133.0 | - |
| rain:0.6 | 50 | 36.0 [24.1, 49.9] | 4 / 28 / 0 | 7.97 | 137.8 | - |
| rain:1.0 | 50 | 36.0 [24.1, 49.9] | 3 / 29 / 0 | 7.99 | 137.7 | - |
| pooled | 350 | 37.7 [32.8, 42.9] | 29 / 189 / 0 | 7.96 | 136.8 | - |

### BC (sparse traffic)

| condition | n | success % [Wilson 95% CI] | coll / off-road / timeout | speed m/s | Wh/km | hard brakes / ep |
|---|---|---|---|---|---|---|
| clear:0.0 | 50 | 62.0 [48.2, 74.1] | 7 / 12 / 0 | 8.13 | 95.9 | - |
| fog:0.3 | 50 | 68.0 [54.2, 79.2] | 8 / 8 / 0 | 8.14 | 93.8 | - |
| fog:0.6 | 50 | 64.0 [50.1, 75.9] | 8 / 10 / 0 | 8.14 | 94.5 | - |
| fog:1.0 | 50 | 70.0 [56.2, 80.9] | 7 / 8 / 0 | 8.14 | 92.6 | - |
| rain:0.3 | 50 | 68.0 [54.2, 79.2] | 7 / 9 / 0 | 8.13 | 94.3 | - |
| rain:0.6 | 50 | 68.0 [54.2, 79.2] | 6 / 10 / 0 | 8.14 | 93.9 | - |
| rain:1.0 | 50 | 66.0 [52.2, 77.6] | 8 / 9 / 0 | 8.14 | 93.7 | - |
| pooled | 350 | 66.6 [61.5, 71.3] | 51 / 66 / 0 | 8.14 | 94.1 | - |

## DAgger vs PPO: seeds gained and lost (paired on seed)

gained = PPO succeeded where DAgger did not; lost = DAgger succeeded where PPO did not.

| PPO variant | condition | pairs | gained | lost |
|---|---|---|---|---|
| PPO (dagger_ppo.py) | clear:0.0 | 50 | 12 | 0 |
| PPO (dagger_ppo.py) | fog:0.3 | 50 | 4 | 0 |
| PPO (dagger_ppo.py) | fog:0.6 | 50 | 0 | 0 |
| PPO (dagger_ppo.py) | fog:1.0 | 50 | 1 | 0 |
| PPO (dagger_ppo.py) | rain:0.3 | 50 | 7 | 0 |
| PPO (dagger_ppo.py) | rain:0.6 | 50 | 0 | 0 |
| PPO (dagger_ppo.py) | rain:1.0 | 50 | 1 | 0 |
| PPO (dagger_ppo.py) | pooled | 350 | 25 | 0 |

## Consistency with results_summary.csv

No differences.
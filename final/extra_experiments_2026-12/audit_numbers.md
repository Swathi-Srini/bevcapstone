# Audit of paper numbers (recomputed from raw CSVs)

Seeds 32000-32049. Speed and Wh/km are means over ALL episodes (including crashes and time-outs). 'pooled' = all conditions the model has (IDM no cap is 50 runs copied to 7 conditions, so its pooled n is 7x inflated; Oracle has rain 0.3 only; Fixed c=0.5 may be partial).
Sources: DAgger = final/modelB_refit4_confirmatory_50seeds_2026-11-27; PPO = bev_policy/outputs/ppo_v4_rs001_* (dagger_ppo.py harness); IDM/oracle/fixed caution/PPO-in-DAgger-harness = their folders under bev_policy/outputs.

### DAgger

| condition | n | success % [Wilson 95% CI] | coll / off-road / timeout | speed m/s | Wh/km (all episodes) | Wh/km (successful episodes) | hard brakes / ep |
|---|---|---|---|---|---|---|---|
| clear:0.0 | 50 | 64.0 [50.1, 75.9] | 5 / 0 / 13 | 6.06 | 115.3 | 92.0 | 4.96 |
| fog:0.3 | 50 | 82.0 [69.2, 90.2] | 5 / 0 / 4 | 6.68 | 89.7 | 80.0 | 3.58 |
| fog:0.6 | 50 | 92.0 [81.2, 96.8] | 4 / 0 / 0 | 6.48 | 69.1 | 66.7 | 2.34 |
| fog:1.0 | 50 | 94.0 [83.8, 97.9] | 3 / 0 / 0 | 5.48 | 55.2 | 54.1 | 1.60 |
| rain:0.3 | 50 | 80.0 [67.0, 88.8] | 4 / 0 / 6 | 6.68 | 111.0 | 99.4 | 5.80 |
| rain:0.6 | 50 | 94.0 [83.8, 97.9] | 3 / 0 / 0 | 6.51 | 74.3 | 72.3 | 2.88 |
| rain:1.0 | 50 | 94.0 [83.8, 97.9] | 3 / 0 / 0 | 5.48 | 56.6 | 55.7 | 1.56 |
| pooled | 350 | 85.7 [81.7, 89.0] | 27 / 0 / 23 | 6.20 | 81.6 | 72.8 | 3.25 |

### PPO (dagger_ppo.py)

| condition | n | success % [Wilson 95% CI] | coll / off-road / timeout | speed m/s | Wh/km (all episodes) | Wh/km (successful episodes) | hard brakes / ep |
|---|---|---|---|---|---|---|---|
| clear:0.0 | 50 | 88.0 [76.2, 94.4] | 6 / 0 / 0 | 8.01 | 91.8 | 87.2 | 2.14 |
| fog:0.3 | 50 | 90.0 [78.6, 95.7] | 5 / 0 / 0 | 7.26 | 80.9 | 76.8 | 1.48 |
| fog:0.6 | 50 | 92.0 [81.2, 96.8] | 4 / 0 / 0 | 6.48 | 69.3 | 67.6 | 0.98 |
| fog:1.0 | 50 | 96.0 [86.5, 98.9] | 2 / 0 / 0 | 5.50 | 58.2 | 57.4 | 0.86 |
| rain:0.3 | 50 | 94.0 [83.8, 97.9] | 3 / 0 / 0 | 7.61 | 94.3 | 90.9 | 2.50 |
| rain:0.6 | 50 | 94.0 [83.8, 97.9] | 3 / 0 / 0 | 6.52 | 72.7 | 71.1 | 1.08 |
| rain:1.0 | 50 | 96.0 [86.5, 98.9] | 2 / 0 / 0 | 5.49 | 59.0 | 58.1 | 0.84 |
| pooled | 350 | 92.9 [89.7, 95.1] | 25 / 0 / 0 | 6.70 | 75.2 | 72.5 | 1.41 |

### IDM capped

| condition | n | success % [Wilson 95% CI] | coll / off-road / timeout | speed m/s | Wh/km (all episodes) | Wh/km (successful episodes) | hard brakes / ep |
|---|---|---|---|---|---|---|---|
| clear:0.0 | 50 | 96.0 [86.5, 98.9] | 2 / 0 / 0 | 7.54 | 74.9 | 71.4 | 0.44 |
| fog:0.3 | 50 | 98.0 [89.5, 99.6] | 1 / 0 / 0 | 6.94 | 64.0 | 63.6 | 0.34 |
| fog:0.6 | 50 | 92.0 [81.2, 96.8] | 4 / 0 / 0 | 6.29 | 56.9 | 55.6 | 0.18 |
| fog:1.0 | 50 | 96.0 [86.5, 98.9] | 2 / 0 / 0 | 5.37 | 48.1 | 48.0 | 0.20 |
| rain:0.3 | 50 | 98.0 [89.5, 99.6] | 1 / 0 / 0 | 7.18 | 78.1 | 75.2 | 0.90 |
| rain:0.6 | 50 | 94.0 [83.8, 97.9] | 3 / 0 / 0 | 6.31 | 58.8 | 57.6 | 0.20 |
| rain:1.0 | 50 | 96.0 [86.5, 98.9] | 2 / 0 / 0 | 5.37 | 48.7 | 48.6 | 0.18 |
| pooled | 350 | 95.7 [93.1, 97.4] | 15 / 0 / 0 | 6.43 | 61.3 | 60.1 | 0.35 |

### IDM no cap

| condition | n | success % [Wilson 95% CI] | coll / off-road / timeout | speed m/s | Wh/km (all episodes) | Wh/km (successful episodes) | hard brakes / ep |
|---|---|---|---|---|---|---|---|
| clear:0.0 | 50 | 96.0 [86.5, 98.9] | 2 / 0 / 0 | 7.55 | 74.9 | 71.4 | 0.64 |
| fog:0.3 | 50 | 96.0 [86.5, 98.9] | 2 / 0 / 0 | 7.55 | 74.9 | 71.4 | 0.64 |
| fog:0.6 | 50 | 96.0 [86.5, 98.9] | 2 / 0 / 0 | 7.55 | 74.9 | 71.4 | 0.64 |
| fog:1.0 | 50 | 96.0 [86.5, 98.9] | 2 / 0 / 0 | 7.55 | 74.9 | 71.4 | 0.64 |
| rain:0.3 | 50 | 96.0 [86.5, 98.9] | 2 / 0 / 0 | 7.55 | 74.9 | 71.4 | 0.64 |
| rain:0.6 | 50 | 96.0 [86.5, 98.9] | 2 / 0 / 0 | 7.55 | 74.9 | 71.4 | 0.64 |
| rain:1.0 | 50 | 96.0 [86.5, 98.9] | 2 / 0 / 0 | 7.55 | 74.9 | 71.4 | 0.64 |
| pooled | 350 | 96.0 [93.4, 97.6] | 14 / 0 / 0 | 7.55 | 74.9 | 71.4 | 0.64 |

### Oracle c

| condition | n | success % [Wilson 95% CI] | coll / off-road / timeout | speed m/s | Wh/km (all episodes) | Wh/km (successful episodes) | hard brakes / ep |
|---|---|---|---|---|---|---|---|
| rain:0.3 | 50 | 80.0 [67.0, 88.8] | 5 / 0 / 5 | 6.60 | 86.7 | 80.0 | 3.98 |
| pooled | 50 | 80.0 [67.0, 88.8] | 5 / 0 / 5 | 6.60 | 86.7 | 80.0 | 3.98 |

### Fixed c=0.5

| condition | n | success % [Wilson 95% CI] | coll / off-road / timeout | speed m/s | Wh/km (all episodes) | Wh/km (successful episodes) | hard brakes / ep |
|---|---|---|---|---|---|---|---|
| clear:0.0 | 50 | 88.0 [76.2, 94.4] | 4 / 0 / 2 | 6.56 | 72.8 | 69.3 | 2.82 |
| fog:0.3 | 50 | 88.0 [76.2, 94.4] | 3 / 0 / 3 | 6.45 | 72.9 | 69.4 | 2.92 |
| fog:0.6 | 50 | 88.0 [76.2, 94.4] | 4 / 0 / 2 | 6.56 | 72.8 | 69.4 | 2.80 |
| fog:1.0 | 50 | 90.0 [78.6, 95.7] | 4 / 0 / 1 | 6.67 | 71.8 | 68.9 | 2.74 |
| rain:0.3 | 50 | 88.0 [76.2, 94.4] | 4 / 0 / 2 | 6.56 | 73.0 | 69.5 | 2.78 |
| rain:0.6 | 50 | 88.0 [76.2, 94.4] | 4 / 0 / 2 | 6.55 | 73.2 | 69.7 | 2.98 |
| rain:1.0 | 50 | 88.0 [76.2, 94.4] | 4 / 0 / 2 | 6.56 | 73.2 | 69.3 | 2.86 |
| pooled | 350 | 88.3 [84.5, 91.2] | 27 / 0 / 14 | 6.56 | 72.8 | 69.4 | 2.84 |

### PPO (DAgger harness)

| condition | n | success % [Wilson 95% CI] | coll / off-road / timeout | speed m/s | Wh/km (all episodes) | Wh/km (successful episodes) | hard brakes / ep |
|---|---|---|---|---|---|---|---|
| clear:0.0 | 50 | 88.0 [76.2, 94.4] | 6 / 0 / 0 | 8.01 | 91.8 | 87.4 | 2.02 |
| rain:0.3 | 50 | 94.0 [83.8, 97.9] | 3 / 0 / 0 | 7.61 | 94.1 | 90.7 | 2.42 |
| pooled | 100 | 91.0 [83.8, 95.2] | 9 / 0 / 0 | 7.81 | 93.0 | 89.1 | 2.22 |

### BC (clear, fixed cam)

| condition | n | success % [Wilson 95% CI] | coll / off-road / timeout | speed m/s | Wh/km (all episodes) | Wh/km (successful episodes) | hard brakes / ep |
|---|---|---|---|---|---|---|---|
| clear:0.0 | 50 | 44.0 [31.2, 57.7] | 4 / 24 / 0 | 7.90 | 132.2 | 91.7 | - |
| fog:0.3 | 50 | 32.0 [20.8, 45.8] | 5 / 29 / 0 | 7.93 | 139.3 | 97.9 | - |
| fog:0.6 | 50 | 36.0 [24.1, 49.9] | 4 / 28 / 0 | 7.99 | 139.6 | 95.8 | - |
| fog:1.0 | 50 | 36.0 [24.1, 49.9] | 5 / 27 / 0 | 8.03 | 138.2 | 102.0 | - |
| rain:0.3 | 50 | 44.0 [31.2, 57.7] | 4 / 24 / 0 | 7.92 | 133.0 | 94.7 | - |
| rain:0.6 | 50 | 36.0 [24.1, 49.9] | 4 / 28 / 0 | 7.97 | 137.8 | 97.4 | - |
| rain:1.0 | 50 | 36.0 [24.1, 49.9] | 3 / 29 / 0 | 7.99 | 137.7 | 94.5 | - |
| pooled | 350 | 37.7 [32.8, 42.9] | 29 / 189 / 0 | 7.96 | 136.8 | 96.1 | - |

### BC (sparse traffic)

| condition | n | success % [Wilson 95% CI] | coll / off-road / timeout | speed m/s | Wh/km (all episodes) | Wh/km (successful episodes) | hard brakes / ep |
|---|---|---|---|---|---|---|---|
| clear:0.0 | 50 | 54.0 [40.4, 67.0] | 3 / 20 / 0 | 8.00 | 101.4 | 77.8 | - |
| fog:0.3 | 50 | 36.0 [24.1, 49.9] | 4 / 28 / 0 | 8.00 | 117.6 | 80.3 | - |
| fog:0.6 | 50 | 36.0 [24.1, 49.9] | 3 / 29 / 0 | 8.04 | 120.1 | 81.8 | - |
| fog:1.0 | 50 | 34.0 [22.4, 47.8] | 6 / 27 / 0 | 8.08 | 119.9 | 83.2 | - |
| rain:0.3 | 50 | 38.0 [25.9, 51.8] | 4 / 27 / 0 | 7.99 | 113.9 | 79.9 | - |
| rain:0.6 | 50 | 34.0 [22.4, 47.8] | 3 / 30 / 0 | 8.02 | 117.4 | 80.1 | - |
| rain:1.0 | 50 | 34.0 [22.4, 47.8] | 4 / 29 / 0 | 8.03 | 120.1 | 80.1 | - |
| pooled | 350 | 38.0 [33.1, 43.2] | 27 / 190 / 0 | 8.02 | 115.8 | 80.2 | - |

### BC sparse (pre-fix, not used)

| condition | n | success % [Wilson 95% CI] | coll / off-road / timeout | speed m/s | Wh/km (all episodes) | Wh/km (successful episodes) | hard brakes / ep |
|---|---|---|---|---|---|---|---|
| clear:0.0 | 50 | 62.0 [48.2, 74.1] | 7 / 12 / 0 | 8.13 | 95.9 | 79.3 | - |
| fog:0.3 | 50 | 68.0 [54.2, 79.2] | 8 / 8 / 0 | 8.14 | 93.8 | 79.9 | - |
| fog:0.6 | 50 | 64.0 [50.1, 75.9] | 8 / 10 / 0 | 8.14 | 94.5 | 79.4 | - |
| fog:1.0 | 50 | 70.0 [56.2, 80.9] | 7 / 8 / 0 | 8.14 | 92.6 | 80.4 | - |
| rain:0.3 | 50 | 68.0 [54.2, 79.2] | 7 / 9 / 0 | 8.13 | 94.3 | 80.1 | - |
| rain:0.6 | 50 | 68.0 [54.2, 79.2] | 6 / 10 / 0 | 8.14 | 93.9 | 79.9 | - |
| rain:1.0 | 50 | 66.0 [52.2, 77.6] | 8 / 9 / 0 | 8.14 | 93.7 | 78.9 | - |
| pooled | 350 | 66.6 [61.5, 71.3] | 51 / 66 / 0 | 8.14 | 94.1 | 79.7 | - |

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
| PPO (DAgger harness) | clear:0.0 | 50 | 12 | 0 |
| PPO (DAgger harness) | rain:0.3 | 50 | 7 | 0 |
| PPO (DAgger harness) | pooled | 100 | 19 | 0 |

## Consistency with results_summary.csv

40 difference(s):
- Fixed c=0.5 clear:0.0: success_pct results_summary=80.0 audit=88.0
- Fixed c=0.5 clear:0.0: mean_speed results_summary=6.188249574859566 audit=6.5550266112454265
- Fixed c=0.5 clear:0.0: wh_per_km_all results_summary=81.57145521570094 audit=72.75491897500301
- Fixed c=0.5 clear:0.0: hard_brake_events results_summary=3.3 audit=2.82
- Fixed c=0.5 clear:0.0: episodes results_summary=10 audit=50
- Fixed c=0.5 fog:0.3: success_pct results_summary=80.0 audit=88.0
- Fixed c=0.5 fog:0.3: mean_speed results_summary=6.188493527549405 audit=6.4480777576426895
- Fixed c=0.5 fog:0.3: wh_per_km_all results_summary=81.18255211990592 audit=72.88337200772969
- Fixed c=0.5 fog:0.3: hard_brake_events results_summary=3.3 audit=2.92
- Fixed c=0.5 fog:0.3: episodes results_summary=10 audit=50
- Fixed c=0.5 fog:0.6: success_pct results_summary=80.0 audit=88.0
- Fixed c=0.5 fog:0.6: mean_speed results_summary=6.18851555226351 audit=6.555499853831675
- Fixed c=0.5 fog:0.6: wh_per_km_all results_summary=81.24222063051684 audit=72.8209858224258
- Fixed c=0.5 fog:0.6: hard_brake_events results_summary=3.2 audit=2.8
- Fixed c=0.5 fog:0.6: episodes results_summary=10 audit=50
- Fixed c=0.5 fog:1.0: success_pct results_summary=80.0 audit=90.0
- Fixed c=0.5 fog:1.0: mean_speed results_summary=6.190916311575561 audit=6.669290161767925
- Fixed c=0.5 fog:1.0: wh_per_km_all results_summary=80.49299259145218 audit=71.7830414187742
- Fixed c=0.5 fog:1.0: hard_brake_events results_summary=3.1 audit=2.74
- Fixed c=0.5 fog:1.0: episodes results_summary=10 audit=50
- Fixed c=0.5 rain:0.3: success_pct results_summary=80.0 audit=88.0
- Fixed c=0.5 rain:0.3: mean_speed results_summary=6.188297162562344 audit=6.555105240106612
- Fixed c=0.5 rain:0.3: wh_per_km_all results_summary=81.00895081814008 audit=72.99772804889102
- Fixed c=0.5 rain:0.3: hard_brake_events results_summary=3.0 audit=2.78
- Fixed c=0.5 rain:0.3: episodes results_summary=10 audit=50
- Fixed c=0.5 rain:0.6: success_pct results_summary=80.0 audit=88.0
- Fixed c=0.5 rain:0.6: mean_speed results_summary=6.187325494446671 audit=6.554985330034661
- Fixed c=0.5 rain:0.6: wh_per_km_all results_summary=82.2848368067384 audit=73.2092465150935
- Fixed c=0.5 rain:0.6: hard_brake_events results_summary=3.2 audit=2.98
- Fixed c=0.5 rain:0.6: episodes results_summary=10 audit=50
- Fixed c=0.5 rain:1.0: success_pct results_summary=80.0 audit=88.0
- Fixed c=0.5 rain:1.0: mean_speed results_summary=6.1888960218887314 audit=6.556223139978072
- Fixed c=0.5 rain:1.0: wh_per_km_all results_summary=82.55580154622453 audit=73.23072709201855
- Fixed c=0.5 rain:1.0: hard_brake_events results_summary=3.2 audit=2.86
- Fixed c=0.5 rain:1.0: episodes results_summary=10 audit=50
- Fixed c=0.5 pooled: success_pct results_summary=80.0 audit=88.28571428571429
- Fixed c=0.5 pooled: mean_speed results_summary=6.188670520735112 audit=6.5563154420867225
- Fixed c=0.5 pooled: wh_per_km_all results_summary=81.47697281838269 audit=72.8114314114194
- Fixed c=0.5 pooled: hard_brake_events results_summary=3.185714285714285 audit=2.842857142857143
- Fixed c=0.5 pooled: episodes results_summary=70 audit=350
# Task A summary (existing data only, no simulator)

Seeds 32000-32049; paired on seed; bootstrap = 10,000 paired resamples; McNemar = exact binomial.
Model labels: DAgger = B_refit4 confirmatory run; PPO_final_rs001 = ppo_from_modelB_dagger_v4_rs001 (only clear and fog 0.3 exist);
PPO_v1_v4 = EARLIER checkpoint ppo_from_modelB_dagger_v1 with v4 estimator (fog 0.3/0.6/1.0, rain 0.3 only);
BC_legacy / PPO5000_legacy = older final_paired_50seed_005 runs (no route-completion, hard-braking or caution columns).
`wh_per_km_ALL_episodes` = all shared seeds; `wh_per_km_SUCCESS_ONLY` = seeds where BOTH models succeeded.

## Coverage (episodes on disk)

| model | clear:0.0 | fog:0.3 | fog:0.6 | fog:1.0 | rain:0.3 | rain:0.6 | rain:1.0 |
|---|---|---|---|---|---|---|---|
| BC_legacy | 50 | 50 | 50 | 50 | 50 | 50 | 50 |
| DAgger | 50 | 50 | 50 | 50 | 50 | 50 | 50 |
| PPO5000_legacy | 50 | 50 | 50 | 50 | 50 | 50 | 50 |
| PPO_final_rs001 | 50 | 50 | 0 | 0 | 0 | 0 | 0 |
| PPO_v1_v4 | 0 | 50 | 50 | 50 | 50 | 1 | 0 |
| PPO_v4_retrained | 0 | 0 | 20 | 0 | 0 | 0 | 0 |

## PPO_final_rs001 vs DAgger (the only conditions where both exist)

### clear:0.0: DAgger minus PPO_final_rs001, n=50
- success 0.64 vs 0.88, diff -0.24, McNemar exact p=0.000 (0 vs 12 discordant)
- route completion -0.143 [-0.220, -0.072] (n=50)
- mean speed -1.95 [-2.82, -1.15] (n=50) m/s
- Wh/km all episodes +23.5 [+13.6, +35.0] (n=50)
- Wh/km successful-in-both +7.1 [+2.3, +12.5] (n=32)

### fog:0.3: DAgger minus PPO_final_rs001, n=50
- success 0.82 vs 0.90, diff -0.08, McNemar exact p=0.125 (0 vs 4 discordant)
- route completion -0.042 [-0.089, -0.007] (n=50)
- mean speed -0.58 [-1.08, -0.20] (n=50) m/s
- Wh/km all episodes +8.8 [+2.4, +17.8] (n=50)
- Wh/km successful-in-both +3.3 [-0.1, +6.9] (n=41)

## PPO_v1_v4 vs DAgger (earlier PPO checkpoint, more conditions)

- fog:0.3 (DAgger minus PPO_v1_v4): success 0.82 vs 0.90, McNemar p=0.219; Wh/km all -67.6 [-75.4, -57.8] (n=50); success-only -74.3 [-79.4, -69.0] (n=40); speed +0.00 [-0.50, +0.40] (n=50)
- fog:0.6 (DAgger minus PPO_v1_v4): success 0.92 vs 0.92, McNemar p=1.000; Wh/km all -75.8 [-79.7, -71.6] (n=50); success-only -76.8 [-80.8, -72.9] (n=46); speed +0.24 [+0.21, +0.27] (n=50)
- fog:1.0 (DAgger minus PPO_v1_v4): success 0.94 vs 0.90, McNemar p=0.625; Wh/km all -66.2 [-70.6, -61.6] (n=50); success-only -65.6 [-70.3, -60.8] (n=44); speed -0.07 [-0.09, -0.05] (n=50)
- rain:0.3 (DAgger minus PPO_v1_v4): success 0.80 vs 0.90, McNemar p=0.125; Wh/km all -49.8 [-58.5, -40.1] (n=50); success-only -59.5 [-66.2, -52.3] (n=39); speed -0.25 [-0.88, +0.29] (n=50)

## Wh/km vs speed (SUCCESSFUL episodes only, per model linear fit; timeouts/crashes excluded)

| model | n | slope_wh_per_km_per_mps | intercept | r | p |
|---|---|---|---|---|---|
| DAgger | 300 | 16.145 | -33.112 | 0.678 | 0.000 |
| PPO_final_rs001 | 89 | 8.227 | 18.884 | 0.271 | 0.010 |
| PPO_v1_v4 | 182 | 23.515 | -5.614 | 0.677 | 0.000 |
| BC_legacy | 234 | 0.752 | 73.614 | 0.009 | 0.894 |
| PPO5000_legacy | 286 | -15.159 | 216.709 | -0.283 | 0.000 |

## Crashes per model and condition

| model | clear:0.0 | fog:0.3 | fog:0.6 | fog:1.0 | rain:0.3 | rain:0.6 | rain:1.0 |
|---|---|---|---|---|---|---|---|
| BC_legacy | 7 | 8 | 7 | 7 | 7 | 6 | 8 |
| DAgger | 5 | 5 | 4 | 3 | 4 | 3 | 3 |
| PPO5000_legacy | 5 | 9 | 10 | 12 | 7 | 8 | 10 |
| PPO_final_rs001 | 6 | 5 | 0 | 0 | 0 | 0 | 0 |
| PPO_v1_v4 | 0 | 5 | 4 | 3 | 5 | 0 | 0 |
| PPO_v4_retrained | 0 | 0 | 2 | 0 | 0 | 0 | 0 |

## Estimator error (mean_caution - true severity), pooled over DAgger and PPO models

| condition | failed | successful |
|---|---|---|
| clear:0.0 | 0.003 | 0.001 |
| fog:0.3 | 0.010 | 0.014 |
| fog:0.6 | -0.003 | 0.004 |
| fog:1.0 | -0.009 | -0.008 |
| rain:0.3 | -0.170 | -0.136 |
| rain:0.6 | -0.029 | -0.008 |
| rain:1.0 | -0.008 | -0.007 |

See the CSVs in this folder for everything else (pairwise_stats.csv, crash_overlap_*.csv, estimator_error_*.csv).
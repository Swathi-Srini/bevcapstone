# PPO-noCaution baseline

The RL counterpart of the BC baselines: a policy with **no caution input**, behaviour-cloned from five
clear-weather demonstrations and then fine-tuned with PPO using the recipe of
`ppo_from_modelB_dagger_v4_rs001`. Code: `bev_policy/dagger_ppo_nocaution.py`.

## Differences to state in the paper

1. **The initial policy is a new BC checkpoint**, `bc_clear_camerabev_5eps.pt`, not the BC-clear baseline in
   the results table (`bc_clear_fixedcam_5eps.pt`). The old one was trained on a different BEV: raw detections
   without the camera corrections, all six ego values, and lane lines drawn by
   `BEVStateAssembler._draw_lane_geometry`, whose ego-frame transform disagrees with
   `bev_rl/adaptive/spec_bev.py` (at heading 0 the road is drawn sideways).
   The new one uses the same demo seeds (300-304, clear, no traffic) and the same training command.
2. **Ego state**: lateral offset, heading error and curvature are zeroed, as for Model B.
3. **Reward**: the rs001 reward, except that the target speed `30 * (1 - c / 3)` km/h uses the simulator's
   **true** weather level for `c` instead of the estimate. Training only; the policy never observes it.
4. One training seed.

In result files, the caution and estimator columns are blank.

## Laptop B: evaluate

Wait for the commit that adds `bev_policy/checkpoints/ppo_nocaution_rs001.zip` and `.json`, then:

```powershell
git fetch origin
git checkout baseline-ppo-nocaution
git pull
(Get-FileHash bev_policy\checkpoints\ppo_nocaution_rs001.zip -Algorithm SHA256).Hash
```

All four of Laptop B's runs, with commit and push after each:

```powershell
powershell -ExecutionPolicy Bypass -File final\extra_experiments_2026-12\nocaution_baseline\LAPTOP_B_START.ps1
```

When the results are in, `python final/extra_experiments_2026-12/nocaution_baseline/analyze_nocaution.py` compares them with rs001 and BC-clear.

To run one by hand instead (`<cond>` = `fog:1.0`, `<name>` = `fog1.0`):

```powershell
python -u -m bev_policy.dagger_ppo_nocaution evaluate `
  --checkpoint bev_policy/checkpoints/ppo_nocaution_rs001.zip `
  --conditions <cond> --seed-start <start> --episodes <n> `
  --max-steps 1600 --traffic-density 0.05 --device cpu --torch-threads 2 `
  --output-dir bev_policy/outputs/ppo_nocaution_rs001_<name>
```

| Run | `<cond>` | `<name>` | `<start>` | `<n>` |
|---|---|---|---|---|
| 1 | `fog:1.0` | `fog1.0` | 32000 | 50 |
| 2 | `rain:1.0` | `rain1.0` | 32000 | 50 |
| 3 | `rain:0.6` | `rain0.6` | 32000 | 50 |
| 4 | `rain:0.3` | `rain0.3_b` | 32025 | 25 |

Laptop A runs `clear:0`, `fog:0.6`, `fog:0.3` and `rain:0.3` seeds 32000-32024 (`rain0.3_a`).
Rerunning the same command skips finished episodes. After each condition:

```powershell
git add -f bev_policy/outputs/ppo_nocaution_rs001_<name>
git commit -m "PPO-noCaution results: <cond>"
git pull --rebase
git push
```

Use the same Python packages as Laptop A: metadrive-simulator 0.4.3, torch 2.15.0 (CPU),
stable_baselines3 2.9.2, ultralytics 8.4.211, numpy 2.4.6, gymnasium 1.4.0.

## Reproduce training (Laptop A)

```powershell
python -m bev_policy.dagger_ppo_nocaution collect
python -m bev_policy.train_bc --data-dir bev_policy/data/clear_5eps_camerabev --checkpoint bev_policy/checkpoints/bc_clear_camerabev_5eps.pt --epochs 60 --batch-size 64 --learning-rate 3e-4 --patience 10 --bev-pool-size 1 --seed 2026
powershell -ExecutionPolicy Bypass -File bev_policy\run_nocaution_train.ps1
```

Progress viewer (second terminal): `powershell -ExecutionPolicy Bypass -File bev_policy\watch_nocaution.ps1`

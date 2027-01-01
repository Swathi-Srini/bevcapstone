# PPO-noCaution baseline

A policy with **no caution input**: camera DAgger without caution, then PPO with the recipe of
`ppo_from_modelB_dagger_v4_rs001`. Code: `bev_rl/adaptive/camera_dagger_nocaution.py` and
`bev_policy/dagger_ppo_nocaution.py`.

| | File |
|---|---|
| Final checkpoint | `bev_policy/checkpoints/ppo_nocaution_dagger_rs001.zip` (+ `.json`, logs) |
| SHA-256 | `c0d8e8de9959b72b73153453ee519c4b1590a6eaebd64b7cf863223bb41679b8` |
| Starting policy | `bev_rl/adaptive/results/camera_dagger_nocaution/e2e_nocaut/iter_3.pt` (4 of 4 clear drives succeeded) |

## State in the paper

1. DAgger follows Model B's recipe (same teacher, training weathers, seeds, settings) without the caution
   input, so the student starts from `ov_split`.
2. Lateral offset, heading error and curvature are zeroed, as for Model B.
3. PPO reward is the rs001 reward, except that the target speed uses the simulator's **true** weather level
   instead of the estimate. Training only; the policy never observes it.
4. One training seed.
5. It is not a counterpart of the BC baselines.

## Superseded first attempt

`ppo_nocaution_rs001` (started from BC on five clear demos) mostly failed by leaving the road and was
replaced. The starting policy could not steer. This choice was made after seeing those results; say so.

## Laptop B: evaluate

```powershell
git fetch origin
git checkout baseline-ppo-nocaution
git pull
powershell -ExecutionPolicy Bypass -File final\extra_experiments_2026-12\nocaution_baseline\LAPTOP_B_START.ps1
```

Laptop B runs `fog:1.0`, `rain:1.0`, `rain:0.6` (seeds 32000-32049) and `rain:0.3` (seeds 32025-32049).
Laptop A runs `clear:0`, `fog:0.6`, `fog:0.3` and `rain:0.3` seeds 32000-32024.
Outputs: `bev_policy/outputs/ppo_nocaution_dagger_rs001_<condition>`.

When all are in: `python final/extra_experiments_2026-12/nocaution_baseline/analyze_nocaution.py`.

## Reproduce (Laptop A)

`powershell -ExecutionPolicy Bypass -File bev_policy\run_nocaution_dagger_pipeline.ps1`
(DAgger, safety gate, PPO, Laptop A's evaluation; it commits and pushes as it goes).

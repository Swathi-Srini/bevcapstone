# PPO initialized from Model B DAgger: training record

## Checkpoint and estimator

- Checkpoint: `ppo_from_modelB_dagger_v1.zip`
- Checkpoint SHA-256: `373b8efbd93d1a877ab176535553ca60ff4b62f2139f1bd01916d1c73200c8d9`
- Initialization / frozen imitation anchor: `bev_rl/adaptive/results/camera_dagger_severity/e2e_sevB/best.pt`
- DAgger checkpoint SHA-256: `5ccc3def852e8f0379d9bf5b5d0d6ad0a3c9f65a5072af0bafcaf33b092fca8b`
- Caution estimator used for both training and the reported PPO 42/50 clear result: `bev_rl/adaptive/results/visibility_sensor/weights.json`
- Estimator SHA-256: `0d2eb1debd4eef3942a049c34abba625f6784bab0ce1e70f4cbce2f3b36ba1d9`
- This is the older scalar `VisibilitySensor` estimator, with `dead_zone=0.19965196946817027`. The v4 estimator and its `P > 0.5` weather-kind threshold were **not** used for this PPO checkpoint.

## Training configuration

- Weather conditions sampled at episode resets: clear 0.0; fog 0.3, 0.6, 1.0; rain 0.3, 0.6, 1.0.
- Traffic density: 0.05; maximum episode length: 600 steps.
- Requested PPO budget: 20,000 steps; completed rollout total: 20,480 steps.
- PPO random seed: 20261201.
- Candidate training scenario IDs: 10000–29999. The checkpoint records the range, not the exact sampled sequence.
- Learning rate `1e-5`, rollout length 512, batch size 64, 2 epochs, target KL 0.005.
- DAgger imitation-anchor coefficient: 5.
- YOLO: `weights/yolov8n.pt`, inference size 640, confidence 0.4; stereo scale 1.0.

Command used:

```powershell
& .\venv\Scripts\python.exe -m bev_policy.dagger_ppo train `
  --dagger-checkpoint .\bev_rl\adaptive\results\camera_dagger_severity\e2e_sevB\best.pt `
  --sensor-weights .\bev_rl\adaptive\results\visibility_sensor\weights.json `
  --timesteps 20000 --max-steps 600 --traffic-density 0.05 `
  --train-seed-start 10000 --train-seed-count 20000 `
  --seed 20261201 --learning-rate 0.00001 --n-steps 512 `
  --batch-size 64 --n-epochs 2 --target-kl 0.005 --anchor-coef 5 `
  --checkpoint-every 5000 `
  --yolo-model .\weights\yolov8n.pt --inference-size 640 `
  --confidence-threshold 0.4 --stereo-scale 1.0 `
  --output .\bev_policy\checkpoints\ppo_from_modelB_dagger_v1
```

## Saved training log

`ppo_from_modelB_dagger_v1_monitor.csv` is the Stable-Baselines3 Monitor log. It contains 63 completed training episodes: mean return 1794.75, mean length 322.10 steps, with lengths from 22 to 600. The final logged episode had return 2104.39 and length 506.

The final console table supplied for the run reported 20,480 total timesteps, mean episode return about 1,790, mean episode length 322, approximate KL 0.00617, anchor loss 0.0527, and value loss 5.73e3. The full terminal stream was not redirected to a file; the Monitor CSV is the complete durable training log available.

## Code provenance limitation

At training time the checkout was based on commit `61a93f3d5121031022ca6a9aa8ac59b9e1f7a983`, but the worktree was modified and `bev_policy/dagger_ppo.py` was untracked. Therefore, that base commit is not an exact clean-source identifier for the checkpoint. The new branch commits the script and its dependencies for reproducible future runs; it cannot retroactively make the original training run a clean-commit run.

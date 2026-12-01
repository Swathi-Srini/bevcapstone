# Differences between the models' evaluation setups (kept as in the existing scripts; nothing harmonised)

| Item | Model A and BC clear / BC sparse | Model B |
|---|---|---|
| Script | `final/RL_Model_A/code/run_eval_RL_model_A.py` (`--checkpoint`, `--label`) | `final/new_weather_existing_models/run_eval.py --model B` |
| Perception | YOLOv8n 320 px, conf 0.25, stereo scale 0.5, no speckle fix | full-resolution pipeline `final/code/pipeline.py`, stereo speckleRange fix, batched YOLO, fast weather kernels |
| Weather noise | `default_rng(20260829 + seed)` | `np.random.seed(20261114 + global_seed*100003 + step)` |
| Weather info to policy | A's BEV is given the weather's visibility horizon (privileged); BC models are given it as well by the same code path (see RL_Model_A docs) | none: caution c is estimated from the weathered camera frame by the SeverityEstimator |
| Scenario reset | `env.reset(seed=seed)` | `env.reset(options={"scenario_seed": seed, "weather": (kind, level)})` |
| Energy mass | `vehicle_mass_kg(env)` | simulator mass |
| Per-step trace | not saved (episode summary only) | speed, throttle, steer, c_hat, kind_hat, gap, energy, depth validity, detections |
Common: MetaDrive 0.4.3, density 0.05, horizon 1600, step 0.1 s, CPU only.

Training-seed audit for the evaluation seeds (5200-5209, 6040-6079): BC clear trained on seeds 300-304; BC sparse on 402-409; Model B (DAgger/estimator) on 7000-7011 and 9000-9049 scenes; Model A PPO samples scenarios from [10, 10010) for 2,048 steps (a handful of episodes), so exact seeds cannot be enumerated.
6040-6079 are referenced nowhere in the repository (6000-6039 was used by an earlier, unrelated evaluation).

# Progress log - final/ (visibility-adaptive pipeline)

Dev clone: `D:\bev_Fresh\bevcapstone_phase3_push`, local branch `final-visibility-adaptive` (from `origin/main` c42556e). Nothing pushed.  Original live working copy untouched.
Python: `D:\bev_Fresh\bevcapstone\venv\Scripts\python.exe` (interpreter only; run with cwd = this clone; `import torch` MUST precede `import metadrive`/stable_baselines3 on this machine, otherwise WinError 1114).

## 2026-11-19 00:07  Phase 1 - compute (measured)
- CPU i7-1360P: 12 cores / 16 threads. RAM 13.7 GB (7.9 GB free at start). **No CUDA** (torch 2.13.0+cpu, Intel Iris Xe only). Disk D: 150 GB free. No other jobs running.
- `weights/yolov8n.pt` copied from the live copy into the clone (`weights/`, git-ignored). Copy only; live copy unchanged.

## Phase 1 - verified facts about the updated repository (read from source, not from summaries)
1. **PPO weather env (`bev_policy/ppo.py: BEVDrivingEnv`)** observation = {BEV 1x64x64, 6 scalars}. The visibility horizon is NOT a network input. It (a) masks the forward BEV beyond the horizon (`visibility_range_m` -> `build_bev_grid`) and (b) enters the REWARD through `weather_speed_limit = clip(3 + 2.5*sqrt(horizon-1), 4, 12)` and the overspeed penalty. The horizon itself is `weather_visibility_horizon(kind, level)`, an analytic function of the CONFIGURED weather level (privileged / config-derived), not an image measurement.
2. **Train/eval perception mismatch in the PPO code path:** `BEVDrivingEnv._observation` calls `run_perception(...)` without `stereo_scale` (default 1.0) and `train_ppo.py` defaults YOLO `inference_size` 640; the reported study evaluated at stereo scale 0.5 / YOLO 320. The checkpoint metadata does not record the training inference size.
3. **Training budget** of the evaluated checkpoint `ppo_bev_adaptive_safety_v1`: 2,048 timesteps (1 default SB3 rollout), training horizon 400, density 0.10, BC start `bc_sparse_traffic_5eps.pt`, BC-anchor 0.5, collision penalty 30, adaptive speed penalty 0.05.
4. **Per-episode study outputs (30000-30019, density 0.10, 500 steps):** outcomes agree with clear weather on 20/19/20/19/18 of 20 seeds for clear/fog.25/fog.75/rain.25/rain.75; the same 8 seeds (30002,3,4,8,9,11,14,15) collide in clear; several collision steps are nearly identical across weathers. Median front-stereo valid fraction per episode is 0 in all five conditions (mean 0.005-0.010). Energy proxy uses 1800 kg; this repo's `bev_rl/energy.py` uses the simulator mass (1100 kg) -> not comparable.
5. **Weather implementations differ** (`YOLO+weather module/weather/weather_utils.py`): old = haze + streak overlay (commit 3355b2d and earlier); new = Beer-Lambert atmospheric scattering on a ground-plane depth prior, wet-road darkening, lens droplets, alpha streaks, analytic `weather_visibility_horizon`. Measured on one frame (fog 1.0): mean |pixel difference| 57 levels. The historical 240-episode evaluation used the OLD implementation (repo state 3355b2d / the live working copy).
6. **Frozen manifest:** `bev_state/assembler.py` is on the frozen list of my pipeline and was modified upstream (lane-geometry drawing when `env` is passed, `boundary` value, `front_depth_map` arg). `camera_dagger.verify_frozen()` therefore aborts in this clone; a NEW manifest is needed for new experiments (old manifests are kept untouched as history).
7. **Different MetaDrive configurations:** `bev_policy/runtime.py` uses `decision_repeat 5`, random lane width/number, `start_seed 10`; my `bev_rl/adaptive` env uses its own config. Neither is silently mixed here.

## Phase 1 - pipeline benchmark (measured, `final/benchmarks/bench_stages.json`, 15 steps per cell, density 0.05, 5 cameras 1200x900, CPU)
| config | sim step | capture | weather+stereo+YOLO | BEV assemble | total s/step |
|---|---|---|---|---|---|
| clear, stereo 1.0, YOLO 640 | 0.22 | 0.07 | 1.32 | 0.03 | 1.64 |
| clear, stereo 0.5, YOLO 320 | 0.24 | 0.08 | 0.24 | 0.02 | 0.59 |
| fog 0.75, stereo 1.0, YOLO 640 | 0.30 | 0.08 | 1.84 | 0.02 | 2.24 |
| fog 0.75, stereo 0.5, YOLO 320 | 0.26 | 0.08 | 1.00 | 0.02 | 1.36 |
| rain 0.75, stereo 1.0, YOLO 640 | 0.19 | 0.07 | 2.13 | 0.03 | 2.42 |
| rain 0.75, stereo 0.5, YOLO 320 | 0.30 | 0.10 | 1.29 | 0.03 | 1.72 |
Environment init 8-10 s. **The new weather transform costs ~0.7-1.1 s per step (five 1200x900 frames), more than YOLO at 320.** Front-depth valid fraction at the episode start (no vehicles in view): 0.14 (clear, 1.0), 0.26 (clear, 0.5), 0.12/0.25 (fog .75), 0.04/0.12 (rain .75).

## Feasibility (derived from the measurements)
- Camera-in-the-loop cost 0.6-2.4 s/step => an episode of ~500 steps is ~5-20 min per worker; my historical logs show 18.3 min/training episode and 1,220 s/evaluation episode on the old (cheaper) weather. RAM allows 2-3 workers.
- Full PPO/DAgger training of a NEW policy through the camera loop (>= 4 rounds x 12 episodes) plus a >=20-seed x 3-condition x 2-model evaluation is ~20+ hours of compute even with 3 workers. It does not fit before the paper deadline (2026-11-19).
- **Decision (reduced scope, documented):** see `FEASIBILITY_AND_DECISIONS.md`.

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

---
## 2026-11-19 (direction change, user decision): visibility-masked BEV + RL   [deadline moved to 2026-11-23]
Dropped: image-statistics visibility regressor; camera-only PPO.  Kept: shared findings 1-7 above (they explain why the camera/stereo path is NOT used for this experiment).

### Additional verified finding (measured, `final/benchmarks/stereo_regression_check.json`)
Upstream `front_stereo_depth` passes `matcher.getSpeckleRange()` (= 0) to `cv2.filterSpeckles` where the historical code used 2: on the same real frame the valid-depth fraction falls 0.463 -> 0.105 (77 % of valid pixels removed; depth values identical where both valid).  This explains the near-zero valid stereo depth in the teammate's PPO study.  The masked-BEV experiment does not run stereo, YOLO or the image weather filter.  (Not fixed upstream; `final/code/pipeline.py` carries a corrected copy for any future camera-path work.)

### Design implemented (code in final/code, tests in final/tests)
- `visibility_mask.py`: V (m) from `weather_visibility_horizon` (upstream, unchanged); radial mask M = [hypot(x,y) <= V] on the 64x64 grid (0.3125 m/cell, ego at row ~56 / col ~32); hidden cells = UNKNOWN (-1) not 0; ego marker always kept; route centreline kept (navigation) by default, boundaries/free space/vehicles hidden beyond V.  5 unit tests pass.
- `masked_env.py`: MetaDrive (no sensors) + ideal-object BEV via the ORIGINAL assembler raster + HD-map overlay + mask; obs = {masked BEV, 6 ego scalars with the checkpoint's normalisation}; weather enters ONLY through the mask; reward = bev_rl.reward (progress, lateral/heading, smoothness, overspeed cap 12 m/s, +20 success, -10 crash/off-road) with NO visibility term; energy = bev_rl/energy.py (simulator mass 1100 kg).
- `evaluate_arms.py`: arms A (frozen imitation policy, unmasked), A_masked (same net, masked), B=<ppo.zip> (BC-initialised PPO, masked).  One MetaDrive engine per process.
- `train_ppo_masked.py`: reuses `bev_policy.ppo.build_bc_initialized_ppo` / `BCAnchoredPPO` unchanged; 10 subprocess envs; mixed weather (clear 25 %, fog 37.5 %, rain 37.5 %, level ~U(0.1,1)); validation seeds 6500-6502; best checkpoint by validation success.
- Seeds: train scenes 7000-7499; validation 6500-6502; pilot 6900-6902; density check 6800-6811; FINAL EVALUATION 6000-6039 (frozen arms A / A_masked were run on them; the PPO arm is evaluated only after checkpoint selection).

### Pilot results (measured; `final/results/pilot_mask/pilot.json`; seeds 6900-6902, density 0.05, horizon 800)
- Clear: masked BEV is bit-identical to the unmasked one; visible cells vs weather: fog 0.25/0.5/0.75/1.0 -> 75/29/10/3.4 %; rain 0.25/0.5/0.75/1.0 -> 85/60/41/29 % (V = 14.0/7.2/3.8/2.1 m and 15.8/11.4/8.9/7.3 m).
- A (unmasked): 9/9 success in clear/fog 1.0/rain 1.0 (it never sees weather).  A_masked: 3/3 success clear, 3/3 success rain 1.0 (slower: 6.1-7.8 m/s), **0/3 fog 1.0 (off-road after 72-86 steps)** -> the non-adaptive network cannot cope with a 3 %-visible BEV; this is the gap PPO has to close.
- Speed without cameras: ~52 env steps/s per process (vs 0.6-2.4 s/step with the camera pipeline).
- A on the ideal-object BEV, clear, 12 seeds (6800-6811): density 0.05 -> 10/12 success; 0.10 -> 9/12; 0.15 -> 7/12 (+2 timeouts).  Density 0.10 chosen for all new experiments (more vehicles inside the 17.5 m window, so hidden cells matter).
- PPO smoke run (24k steps requested, stopped at ~20k): updates applied (approx KL 0.010, clip fraction 0.07, parameter distance from init 0.87, action drift vs initial policy 0.09); one validation cycle completed (3 min, includes simulation under contention).

### PPO attempts (all measured; logs in final/logs, checkpoints in final/checkpoints)
- **r1** (lr 1e-4, bc 0.05, encoders trainable, SB3 default log_std -1.5): validation at 102k steps = 0/25 success, route completion 0.054 (policy collapsed, even in clear).  Diagnosis from the CSV: explained variance of the critic stayed 0.06-0.10 while the BC-anchor loss rose 0.004 -> 0.055.  Stopped.
- **r2** (lr 3e-5, bc 0.1, critic warm-up, encoders frozen, log_std -1.5): initial validation of the untouched initial policy on the masked BEV = 12/25 (48 %; clear 40 %, fog 0.5 60 %, fog 1.0 20 %, rain 0.5 60 %, rain 1.0 60 %; 5 seeds per condition, density 0.10).  `train_episodes.jsonl` showed that in TRAINING almost every episode ended off-road even in clear weather (clear: 9 off-road / 1 success).  Cause: gSDE exploration std 0.22 is far above what the imitation policy tolerates.  Stopped.
- **noise_check.py** (clear, train scenes 7000-7009, stochastic policy, no updates): std 0.22 -> 0/10 success; 0.082 -> 6/10; 0.030 -> 9/10 (`final/results/noise_check.json`).
- **r3** (running; lr 3e-5, bc 0.1, critic warm-up 40k steps, encoders frozen, log_std -3.0 = std 0.05, 12 envs, horizon 800, density 0.10, 1.5 M steps, validation every 50k): early training episodes now ~45 % success across weathers (a usable learning signal).

### Frozen baselines on the FINAL evaluation seeds (6000-6039, density 0.10, horizon 1600; `final/results/baselines_d0.10`, analysis in `final/results/analysis_baselines`)
| condition (V) | A (unmasked) | A_masked |
|---|---|---|
| clear | 33/40 | 34/40 |
| fog 0.5 (7.2 m) | 32/40 | 31/40 |
| fog 1.0 (2.1 m) | 34/40 | **0/40** (34 off-road, 6 crash) |
| rain 0.5 (11.4 m) | 34/40 | 31/40 |
| rain 1.0 (7.3 m) | 33/39 | 32/39 |
Energy (Wh/km, both-success pairs): A_masked is +20 % (fog 0.5) and +28 % (rain 1.0) above A.  **Simulator non-determinism:** A ignores weather by construction, yet its five "weather" replicates of the same seed give identical outcomes on only 37/40 seeds (seeds 6002, 6015, 6030 differ; traces identical to step 100, then diverge) -> a noise floor for every paired comparison; to be stated as a limitation.

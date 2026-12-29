# CAB-Drive: Reinforcement Learning for Autonomous Vehicle Control under Fog and Rain with Camera-Estimated Caution

A camera-based driving system in the MetaDrive simulator (v0.4.3). It builds a bird's-eye-view (BEV) grid from five cameras, estimates a caution value from the front camera image, and gives that value to a driving policy. The policy is trained with DAgger and refined with PPO.

Status: research record (December 2026). The numbers below come from the episode files committed here and match the accompanying paper.

## Research question

Weather-aware driving controllers are usually given the weather by the simulator. A deployed vehicle only has its sensors. Can a caution value estimated from camera images stand in for the weather label, and what behaviour does it produce?

No safety claim is made. Weather changes only the camera images in this simulator, so success does not depend on severity; the measured effect of the caution value is a change in speed and estimated energy.

## The system

```
5 cameras -> synthetic fog / rain -> YOLOv8n + front stereo depth -> 64x64 BEV grid --+
front-left image -> weather estimator -> caution value c (0 to 1) ------------------+--> policy --> steering, throttle / brake
vehicle state (speed, route progress, goal distance) --------------------------------+
```

- **Cameras and weather.** Five RGB cameras (front-left / front-right stereo pair, left, right, rear). Fog and rain are applied to the images only (`YOLO+weather module/weather/weather_utils.py`). Road friction and vehicle dynamics are unchanged.
- **Perception.** YOLOv8n (confidence 0.4) and semi-global matching on the front stereo pair give detections and depth. `bev_state/camera_grid_builder.py` builds the 64x64 grid.
- **Weather estimator.** Seven image statistics feed a clear / fog / rain classifier and per-weather severity regressors, smoothed over time (EMA 0.15). Output: caution c (0 in clear weather). Version used everywhere: `final/estimator_refit_new_weather_2026-11-27/estimator_new_weather_v4.json`.
- **Policy** (`bev_policy/model.py`, `BEVScalarPolicy`). CNN on the BEV grid, MLP on ego state, small branch for c, two outputs [steering, throttle/brake].
- **Stage 1, DAgger.** A rule-based teacher (target speed 30(1 - c/3) km/h, gap 10 + 15c m) labels states. Training weather: clear, fog 0.3 / 0.8 / 1.0, rain 0.2 / 0.6 / 1.0. Fog 0.6 and rain 0.3 are never seen in training. Training uses the true severity; testing uses the image estimate.
- **Stage 2, DAgger + PPO** (`ppo_from_modelB_dagger_v4_rs001`). PPO starts from the Stage 1 network and is anchored to a frozen copy of it (anchor coefficient 10). 20,480 steps (n_steps 512), learning rate 1e-5, target KL 0.005, reward scale 0.01, one training seed, training scenarios 10000-29999 in all seven evaluation conditions. Settings: `bev_policy/checkpoints/ppo_from_modelB_dagger_v4_rs001.json`.
- **Baselines.** Two behaviour-cloning policies trained on five clear-weather demonstrations (no traffic; sparse traffic), without caution input. A privileged rule-based IDM reference (reads lead vehicle and lane geometry from the simulator).

## Evaluation protocol

- 7 conditions: clear; fog 0.3 / 0.6 / 1.0; rain 0.3 / 0.6 / 1.0.
- 50 episodes per system per condition, seeds 32000-32049, identical across systems (paired). Traffic density 0.05, at most 1600 steps.
- Energy is an estimate of positive traction work on a flat road (1100 kg, Cd 0.23, 2.22 m^2, Crr 0.01; no drivetrain loss, regeneration or slope), `bev_rl/energy.py`. It is not a battery measurement.
- Statistics: exact McNemar on paired successes with Holm correction; Wilcoxon signed-rank for paired speed and energy.

## Results (success %, 50 episodes each)

| Condition | DAgger | DAgger + PPO | Fixed c = 0.5 | IDM (capped, privileged) |
|---|---|---|---|---|
| Clear | 64 | 88 | 88-90 | 96 |
| Fog 0.3 | 82 | 90 | 88-90 | 98 |
| Fog 0.6 | 92 | 92 | 88-90 | 92 |
| Fog 1.0 | 94 | 96 | 88-90 | 96 |
| Rain 0.3 | 80 | 94 | 88-90 | 98 |
| Rain 0.6 | 94 | 94 | 88-90 | 94 |
| Rain 1.0 | 94 | 96 | 88-90 | 96 |
| **Pooled** | **85.7** | **92.9** | **88.3** | **95.7** |

Per-condition values, confidence intervals, speeds, energy and brake counts for every system: `final/extra_experiments_2026-12/audit_numbers.md`.

Main findings:

- **Caution drives the speed response.** DAgger's mean speed falls from about 6.5 m/s at severity 0.6 to about 5.5 m/s at 1.0 in fog and rain (all episodes; per-condition values in `audit_numbers.md`). Setting c = 0 with the degraded images unchanged raised speed back to the clear-weather value in a 20-episode check.
- **Success does not depend on severity here.** A constant c = 0.5 reaches 88.3% pooled (309 of 350), with speed 6.45-6.67 m/s and 71.8-73.2 Wh/km in every condition. Six seeds account for all 41 failures.
- **Energy at severity 1.0** (fog / rain): DAgger 55.2 / 56.6, PPO 58.2 / 59.0, constant 71.8 / 73.2 Wh/km, i.e. 19-23% lower for the adaptive policies.
- **PPO** raises pooled success from 85.7% to 92.9% (25 seeds gained, 0 lost; 23 of the 25 in clear, fog 0.3 and rain 0.3) and cuts hard brakes from 3.2 to 1.4 per episode. In clear weather it drives faster (8.0 m/s) and uses 26% more estimated energy than a constant policy (91.8 vs 72.8 Wh/km). We read its gain as better driving, not a weather effect.
- **IDM** (privileged) reaches 95.7%, above both learned policies. Without the speed cap it shows no weather response (96.0%, 7.55 m/s).
- **BC baselines** reach 34-54% and mostly fail by leaving the road. DAgger is 36-60 points above them in degraded weather.
- **Oracle caution** (true severity) at rain 0.3 matched estimated caution (80%). This was run in that one condition only.

## Limitations

- Simulation only; weather alters images, not dynamics or friction. One simulator, synthetic weather.
- The speed response imitates a hand-written teacher rule.
- PPO: one training seed, trained on the evaluation conditions. The PPO and DAgger results come from different evaluation harnesses (`dagger_ppo.py` vs the Stage 1 runner). Re-running PPO inside the DAgger evaluator reproduced its success for clear (88%) and rain 0.3 (94%) only; the other five conditions were not re-run.
- The BC baselines differ in data, inputs and evaluator (their evaluator masks the BEV grid beyond a weather-dependent visibility horizon). They do not isolate weather conditioning.
- The IDM reads simulator ground truth; the no-cap IDM's 50 runs are copied across all seven conditions.
- The estimator is weak for light rain (type recall 0.57 at rain 0.3).
- Energy is a model estimate, not a battery measurement.
- Related weather-aware RL controllers use supplied weather and other simulators, so they are not compared.

## Where things are

| What | Path |
|---|---|
| Stage 1 checkpoint (SHA-256 5ccc3def...8b) | `bev_rl/adaptive/results/camera_dagger_severity/e2e_sevB/best.pt` |
| Stage 1 results (350 episodes) | `final/modelB_refit4_confirmatory_50seeds_2026-11-27/` |
| Estimator (SHA-256 4d61d82d...35) | `final/estimator_refit_new_weather_2026-11-27/estimator_new_weather_v4.json` |
| Stage 2 code | `bev_policy/dagger_ppo.py`, `bev_policy/ppo.py` |
| Stage 2 checkpoint (SHA-256 226ac082...2d) and settings | `bev_policy/checkpoints/ppo_from_modelB_dagger_v4_rs001.zip`, `.json`, `_monitor.csv`, `_console.log` |
| Stage 2 results | `bev_policy/outputs/ppo_v4_rs001_*` |
| PPO in the DAgger evaluator | `bev_policy/outputs/ppo_in_daggerharness_*` |
| IDM, fixed caution, oracle | `bev_policy/outputs/idm_capped_*`, `idm_nocap_*`, `fixedc05_*`, `oracle_rain_0.3` |
| Extra-experiment code, audit and tables | `final/extra_experiments_2026-12/` (`audit_numbers.md` is the reference table) |
| BC checkpoints and results | `bev_policy/checkpoints/bc_*_fixedcam_5eps.pt`, `bev_policy/outputs/bc_*_fixedcam_50seed/` |
| Energy model | `bev_rl/energy.py` |

`bev_policy/outputs/` is git-ignored; result folders were added with `git add -f`. Older folders (`docs/`, `report/`, `trained_models/`, earlier PPO versions such as `ppo_from_modelB_dagger_v1_*`, `final/expanded_weather_eval_50seeds_2026-11-23/`) record earlier stages and are not used for the numbers above.

## Setup and running

Python 3.11 on Windows (PowerShell).

```
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements-lock.txt
```

Stage 2, one condition:

```
python -m bev_policy.dagger_ppo evaluate `
  --checkpoint bev_policy/checkpoints/ppo_from_modelB_dagger_v4_rs001.zip `
  --dagger-checkpoint bev_rl/adaptive/results/camera_dagger_severity/e2e_sevB/best.pt `
  --estimator-type v4_threshold `
  --sensor-weights final/estimator_refit_new_weather_2026-11-27/estimator_new_weather_v4.json `
  --yolo-model weights/yolov8n.pt `
  --conditions "fog:0.3" --episodes 50 --seed-start 32000 `
  --max-steps 1600 --traffic-density 0.05 `
  --output-dir bev_policy/outputs/my_stage2_run
```

Each condition takes hours on a CPU (about 10-25 minutes per episode); allow 4-6 GB of RAM per process. Tests:

```
python -m unittest discover -s ".\YOLO+weather module\tests" -v
python -m unittest discover -s tests -t . -v
```

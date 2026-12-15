# Reinforcement Learning for Autonomous Vehicle Control under Fog and Rain

A camera-based driving system in the [MetaDrive](https://github.com/metadriverse/metadrive) simulator (v0.4.3). It builds a bird's-eye-view (BEV) grid from five cameras, estimates how bad the weather is from the front camera, and adapts its driving to it.

> **Status: frozen research record (December 2026).** The code, checkpoints and results in this repository are final and will not change. The numbers below come from the episode files committed here. Section [Where things are](#where-things-are) names the file behind each table. Where a result's source files are not in the repository, this README says so.

## Research question

Can a driving policy that takes a weather-severity value estimated from the camera image drive more safely and use less energy in synthetic fog and rain than policies that do not, and does reinforcement learning on top of imitation learning improve it?

## The system

```
5 cameras -> synthetic fog / rain -> YOLOv8n + front stereo depth -> 64x64 bird's-eye-view grid --+
front-left image -> weather estimator -> caution value c (0 to 1) -------------------------------+--> policy --> steering, throttle / brake
vehicle state (speed, route progress, goal distance) --------------------------------------------+
```

- **Cameras and weather.** Five RGB cameras (front-left / front-right stereo pair, left, right, rear). Fog and rain are applied to the images only (`YOLO+weather module/weather/weather_utils.py`). Fog and rain severities run from 0 to 1. Weather does not change road friction or vehicle dynamics.
- **Perception.** YOLOv8n detects vehicles in the front-left, left, right and rear views (confidence 0.4, 640 px). Semi-global matching on the front stereo pair (0.5 m baseline) gives depth. The camera grid builder (`bev_state/camera_grid_builder.py`) places detections in a 64x64 grid covering 10 m to each side, 17.5 m ahead and 2.5 m behind, and draws the route and lane boundaries from the simulator map. No simulator vehicle position reaches the policy.
- **Weather estimator.** Seven statistics of the front-left image (Laplacian variance, mean gradient, contrast, dark channel, brightness, saturation, edge density) feed a clear / fog / rain classifier and a per-weather severity regressor. The output is smoothed over time and gives the caution value `c` (0 in clear weather).
- **Policy network** (`bev_policy/model.py`, `BEVScalarPolicy`). A CNN on the BEV grid, an MLP on the ego state, and a small branch for `c`, fused into a two-output head: `[steering, throttle/brake]`.
- **Stage 1, DAgger (proposed system).** The policy is pre-trained on simulator-derived BEV grids and then trained with Dataset Aggregation on camera-built grids (4 rounds of 12 episodes, traffic density 0.05). A rule-based teacher labels the states: target speed `30 (1 - c/3)` km/h and following gap `10 + 15 c` m, with time-to-collision braking and a curve speed limit. Training weather: clear, fog 0.3 / 0.8 / 1.0, rain 0.2 / 0.6 / 1.0. Fog 0.6 and rain 0.3 were never used in training, so they are unseen severities at test time. During training the policy received the true severity; at test time it receives the estimate.
- **Stage 2, DAgger + PPO.** Proximal Policy Optimization starts from the Stage 1 network. It ran 20,480 steps on training scenarios 10000-29999 (separate from the test seeds), with all seven weather conditions, learning rate 1e-5 and target KL 0.005. An action anchor (coefficient 5) keeps it close to the frozen Stage 1 policy, and the reward includes an energy penalty. Full record: `bev_policy/checkpoints/ppo_from_modelB_dagger_v1_training_record.md`.
- **Baselines.** Two behaviour-cloning (BC) policies, each trained on five clear-weather demonstration episodes: *BC no traffic* (no surrounding vehicles) and *BC sparse* (traffic density 0.05). Neither receives a caution value.

## Evaluation protocol

- 7 conditions: clear; fog 0.3 / 0.6 / 1.0; rain 0.3 / 0.6 / 1.0.
- 50 episodes per system per condition, seeds 32000-32049, the same seeds for every system (paired). Traffic density 0.05, at most 1600 steps (160 s).
- Outcomes: success (route completed), crash, off-road, timeout.
- Energy is an estimate of positive traction work on a flat road with no regeneration (1100 kg, 0.1 s steps, `bev_rl/energy.py`). It is not a battery measurement.
- Statistics: exact McNemar test on paired successes with Holm correction; Wilcoxon signed-rank test for paired speed and energy.

## Results

### Success rate (%)

| Condition | Stage 1: DAgger (proposed) | Stage 2: DAgger + PPO | BC no traffic | BC sparse |
|---|---|---|---|---|
| Clear | 64 | 90 | 44 | 54 |
| Fog 0.3 | 82 | 90 | 32 | 36 |
| Fog 0.6 | 92 | 92 | 36 | 36 |
| Fog 1.0 | 94 | 90 | 36 | 34 |
| Rain 0.3 | 80 | 90 | 44 | 38 |
| Rain 0.6 | 94 | 90 | 36 | 34 |
| Rain 1.0 | 94 | 90 | 36 | 34 |

### How the episodes ended (success / crash / off-road / timeout, out of 50)

| Condition | Stage 1: DAgger | Stage 2: DAgger + PPO | BC no traffic |
|---|---|---|---|
| Clear | 32 / 5 / 0 / 13 | 45 / 3 / 1 / 1 | 22 / 4 / 24 / 0 |
| Fog 0.3 | 41 / 5 / 0 / 4 | 45 / 5 / 0 / 0 | 16 / 5 / 29 / 0 |
| Fog 0.6 | 46 / 4 / 0 / 0 | 46 / 4 / 0 / 0 | 18 / 4 / 28 / 0 |
| Fog 1.0 | 47 / 3 / 0 / 0 | 45 / 3 / 2 / 0 | 18 / 5 / 27 / 0 |
| Rain 0.3 | 40 / 4 / 0 / 6 | 45 / 5 / 0 / 0 | 22 / 4 / 24 / 0 |
| Rain 0.6 | 47 / 3 / 0 / 0 | 45 / 4 / 1 / 0 | 18 / 4 / 28 / 0 |
| Rain 1.0 | 47 / 3 / 0 / 0 | 45 / 3 / 2 / 0 | 18 / 3 / 29 / 0 |

Stage 1 fails in clear weather and light rain mainly by stopping and timing out. The BC baselines fail mainly by leaving the road.

### Speed over successful episodes (m/s)

| Condition | Stage 1: DAgger (proposed) | Stage 2: DAgger + PPO | BC no traffic | BC sparse |
|---|---|---|---|---|
| Clear | 7.90 | 7.18 | 8.08 | 8.15 |
| Fog 0.3 | 7.20 | 6.71 | 8.19 | 8.25 |
| Fog 0.6 | 6.49 | 6.25 | 8.25 | 8.33 |
| Fog 1.0 | 5.49 | 5.56 | 8.25 | 8.36 |
| Rain 0.3 | 7.48 | 6.94 | 8.14 | 8.22 |
| Rain 0.6 | 6.52 | 6.27 | 8.20 | 8.27 |
| Rain 1.0 | 5.48 | 5.56 | 8.21 | 8.32 |

### Estimated energy (Wh/km), all episodes / successful episodes

| Condition | Stage 1: DAgger (proposed) | Stage 2: DAgger + PPO | BC no traffic | BC sparse |
|---|---|---|---|---|
| Clear | 115 / 92 | 164 / 160 | 132 / 92 | 101 / 78 |
| Fog 0.3 | 90 / 80 | 157 / 154 | 139 / 98 | 118 / 80 |
| Fog 0.6 | 69 / 67 | 145 / 144 | 140 / 96 | 120 / 82 |
| Fog 1.0 | 55 / 54 | 121 / 120 | 138 / 102 | 120 / 83 |
| Rain 0.3 | 111 / 99 | 161 / 158 | 133 / 95 | 114 / 80 |
| Rain 0.6 | 74 / 72 | 147 / 146 | 138 / 97 | 117 / 80 |
| Rain 1.0 | 57 / 56 | 121 / 120 | 138 / 94 | 120 / 80 |

### Stage 1 against its own clear-weather runs (same seed, both runs successful)

| Condition | Pairs | Mean speed | Energy per km | Hard brakes per km | Trip time |
|---|---|---|---|---|---|
| Fog 0.3 | 31 | -9% | -16% | -33% | +10% |
| Fog 0.6 | 31 | -18% | -30% | -62% | +22% |
| Fog 1.0 | 30 | -31% | -43% | -69% | +44% |
| Rain 0.3 | 32 | -5% | +3% | -1% | +5% |
| Rain 0.6 | 31 | -18% | -24% | -43% | +21% |
| Rain 1.0 | 30 | -31% | -41% | -71% | +44% |

The both-successful filter was chosen after seeing the data. Full table with p-values: `final/modelB_refit4_confirmatory_50seeds_2026-11-27/results_tables.md`.

### What the results show

- Stage 1 succeeded more often than both baselines in all six fog and rain conditions (exact McNemar, Holm-corrected p <= 2.4e-4). The clear-weather differences were not significant.
- Stage 1 slows down as fog or rain gets heavier. At severity 1.0 it drove about 31% slower and used 41-43% less estimated energy per kilometre than in its own clear-weather runs. Most of the energy saving follows from the lower speed. In light rain (0.3) it barely slowed down and saved no energy, because the estimator under-reads light rain (below).
- Stage 2 raised clear-weather success from 64% to 90% (p = 0.0023), mostly by removing the Stage 1 timeouts, and kept 90-92% in fog and rain, where it did not differ significantly from Stage 1. It used more estimated energy than Stage 1 in every condition.
- Crash rates were similar for all three systems with result files here (3-5 crashes in 50 episodes per condition). The gains over BC come from fewer off-road exits, not fewer crashes.

### Is the caution value responsible?

The Stage 1 policy was run with `c` estimated from the image and again with `c` forced to 0, on the same 20 scenarios:

| Run | Success | Max speed (m/s) | Mean speed (m/s) | Wh/km |
|---|---|---|---|---|
| Clear, estimated c | 15/20 | 8.37 | 7.12 | 108.2 |
| Fog 1.0, estimated c | 18/20 | 5.65 | 5.48 | 55.8 |
| Fog 1.0, c = 0 | 15/20 | 8.37 | 7.16 | 106.0 |
| Rain 1.0, estimated c | 18/20 | 5.73 | 5.48 | 57.0 |
| Rain 1.0, c = 0 | 16/20 | 8.37 | 7.44 | 105.8 |

With `c = 0` the speed returned to the clear-weather value although the images still contained fog or rain. So the slowing comes from the caution input, not from the degraded images themselves.

### Weather estimator accuracy

The estimator was refit four times on the final weather module. Each attempt was checked against pre-registered gates on fresh held-out scenes; attempts 1-3 failed a gate and are kept in the repository. Attempt 4 (scenes 8600-8607) passed all gates and is the estimator used in every result above.

| Condition | Weather-type recall | Mean estimated c (true) |
|---|---|---|
| Clear | 0.98 | 0.00 (0) |
| Fog 0.3 / 0.6 / 1.0 | 0.98 / 1.00 / 1.00 | 0.27 / 0.57 / 1.00 |
| Rain 0.3 / 0.6 / 1.0 | 0.57 / 0.99 / 1.00 | 0.17 / 0.58 / 0.98 |

Estimated `c` exceeded 0.05 on 2.2% of clear frames. Light rain is the weak case. The attempt-4 decision threshold was chosen by cross-validation on the 60 scenes of the earlier attempts. Records: `final/estimator_refit_new_weather_2026-11-27/` (`PREREGISTRATION_attempt*.md`, `heldout_report_attempt*.md`).

## Scope and limitations

- All results come from simulation. Weather changes the camera images only, not road friction or vehicle dynamics.
- Route, lane boundaries and ego state are taken from the simulator.
- Clear-weather success of Stage 1 is limited (64%), and the weather estimate is weak in light rain.
- The BC baselines differ from the proposed system in demonstrations, data volume and inputs. Their evaluator (`bev_policy/evaluate.py`) also masks the BEV grid beyond a visibility horizon computed from the weather setting (for example 2.1 m in fog 1.0), which Stages 1 and 2 do not do. Part of their drop from clear to fog and rain may come from this mask.
- Stage 2 was trained on scenarios 10000-29999, separate from the test seeds. The test seeds had been inspected in earlier evaluations, so Stage 2 results are exploratory. Stage 2 was trained with an earlier weather estimator (`bev_rl/adaptive/results/visibility_sensor/weights.json`) than the one used to evaluate it.
- One training run was made per system, one traffic density (0.05) was tested, and real-time execution was not assessed.
- Energy is a model estimate, not a battery measurement.

## Where things are

| What | Path |
|---|---|
| Stage 1 checkpoint (SHA-256 `5ccc3def…8b`) | `bev_rl/adaptive/results/camera_dagger_severity/e2e_sevB/best.pt` |
| Stage 1 training | `bev_rl/adaptive/camera_dagger_severity.py` (wraps `camera_dagger.py`) |
| Stage 1 results (350 episodes, tables) | `final/modelB_refit4_confirmatory_50seeds_2026-11-27/` (`episodes_raw.csv`, `results_tables.md`) |
| Stage 1 evaluation runner and hash pins | `final/estimator_refit_new_weather_2026-11-27/run_eval_modelB_refit4_estimator.py`, `checkpoint_sha256_refit4.json` |
| Weather estimator used in evaluation (SHA-256 `4d61d82d…35`) | `final/estimator_refit_new_weather_2026-11-27/estimator_new_weather_v4.json` |
| Estimator code | `bev_rl/adaptive/severity_estimator.py`, `bev_rl/adaptive/visibility_sensor.py` |
| Stage 2 code | `bev_policy/dagger_ppo.py`, `bev_policy/ppo.py`, `bev_policy/continue_dagger_ppo.py` |
| Stage 2 checkpoint (SHA-256 `373b8efb…d9`) and training record | `bev_policy/checkpoints/ppo_from_modelB_dagger_v1.zip`, `..._training_record.md`, `..._monitor.csv` |
| Stage 2 results, clear | `bev_policy/outputs/ppo_from_modelB_dagger_v1_v4_clear_50seed/` |
| Stage 2 results, fog and rain | `bev_policy/outputs/ppo_from_modelB_dagger_v1_v4_fog_rain_50seed/` |
| BC no traffic checkpoint and results | `bev_policy/checkpoints/bc_clear_fixedcam_5eps.pt`, `bev_policy/outputs/bc_clear_fixedcam_50seed/` |
| BC sparse checkpoint | `bev_policy/checkpoints/bc_sparse_fixedcam_5eps.pt` |
| BC training and evaluation | `bev_policy/collect_demos.py`, `bev_policy/train_bc.py`, `bev_policy/evaluate.py` |
| Energy model | `bev_rl/energy.py` |
| Camera rig, weather and detection | `camera/`, `YOLO+weather module/` |
| BEV assembler and camera grid builder | `bev_state/` |
| YOLO weights | `weights/yolov8n.pt` |

The BC sparse result files and the caution-off episode files behind the tables above are not in this repository. `bev_policy/outputs/sparse_BC_005train_50seed/` is an earlier BC sparse run on the same seeds and is not the source of the BC sparse numbers.

### Repository layout

```text
bevcapstone/
|- bev_policy/             BEV policy network, BC training/evaluation, PPO and DAgger+PPO (Stage 2), checkpoints, outputs
|- bev_rl/                 Energy model, reward, telemetry, statistics
|  `- adaptive/            Teachers, DAgger trainers (Stage 1), weather/severity estimators, evaluations, results/
|- bev_state/              BEV assembler and camera grid builder
|- YOLO+weather module/    Synthetic weather, YOLO wrapper, stereo depth, live perception demo, tests
|- camera/                 Five-camera capture
|- final/                  Final evaluations: estimator refits, Stage 1 confirmatory run, earlier expanded evaluation
|- baseline/bc_metadrive/  Early 259-D vector-observation BC baseline
|- trained_models/         Earlier imitation and RL models with a hash manifest
|- report/                 Reports, paper drafts, figure scripts
|- docs/                   Earlier status notes, code maps, original specification
|- tests/  tools/  repository_tools/
`- requirements.txt, requirements-lock.txt
```

## Earlier stages of the project

The folders `docs/`, `report/`, `trained_models/`, `bev_rl/adaptive/results/` and the module READMEs record earlier stages. They describe the state at the time they were written and may be out of date. In order:

1. **Perception and BC baseline (Aug-Sep 2026).** Camera rig, stereo depth, YOLO with synthetic weather, BEV assembler, and a 5-demonstration BC policy (`bev_policy/`, `baseline/bc_metadrive/`).
2. **Simulator-grid DAgger and caution study (Nov 2026).** DAgger-trained BEV models and a caution-aware model on simulator-derived grids, a 200-episode, five-model comparison and an always-cautious control (`report/Five_Model_Comparison.pdf`, `bev_rl/adaptive/results/n200_*`).
3. **Early reinforcement learning (Nov 2026).** Four PPO attempts with rescaled rewards; none improved on imitation (`trained_models/04_Reinforcement_Learning_Attempts/`, `report/latest_14th_Nov_26.pdf`).
4. **Camera pipeline (Nov 2026).** Camera grid builder with geometric corrections, camera-pipeline DAgger, and a 20-seed paired study of the image-severity-adaptive policy (`docs/phase3/`, `docs/GEOMETRIC_CORRECTIONS.md`).
5. **PPO weather pilots (Nov 2026).** BC-initialized PPO with a safety-shaped reward (`bev_policy/outputs/ppo_weather_generalization_20_stereo05/`). A pipeline check, not a reliable driver.
6. **Final evaluation (Nov-Dec 2026).** Estimator refits, the Stage 1 confirmatory run, Stage 2, and the baselines on seeds 32000-32049 (this README). `final/expanded_weather_eval_50seeds_2026-11-23/` is an earlier, stopped evaluation with the original estimator and is not used above.

## Setup

Python 3.11, on Windows (the commands below use PowerShell).

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements-lock.txt
```

`requirements-lock.txt` pins the versions used (MetaDrive 0.4.3, CPU PyTorch, Stable-Baselines3, Ultralytics). `requirements.txt` lists the same main packages without pins.

## Running an evaluation

Stage 2, one condition:

```powershell
python -m bev_policy.dagger_ppo evaluate `
  --checkpoint bev_policy/checkpoints/ppo_from_modelB_dagger_v1.zip `
  --dagger-checkpoint bev_rl/adaptive/results/camera_dagger_severity/e2e_sevB/best.pt `
  --estimator-type v4_threshold `
  --sensor-weights final/estimator_refit_new_weather_2026-11-27/estimator_new_weather_v4.json `
  --yolo-model weights/yolov8n.pt `
  --conditions "fog:0.3" --episodes 50 --seed-start 32000 `
  --max-steps 1600 --traffic-density 0.05 `
  --output-dir bev_policy/outputs/my_stage2_run
```

A BC baseline, one condition:

```powershell
python -m bev_policy.evaluate `
  --checkpoint bev_policy/checkpoints/bc_clear_fixedcam_5eps.pt `
  --weather fog --weather-level 0.3 --episodes 50 --seed 32000 `
  --num-scenarios 40000 --max-steps 1600 --traffic-density 0.05 `
  --confidence-threshold 0.4 --yolo-model weights/yolov8n.pt `
  --output-dir bev_policy/outputs/my_bc_run
```

The Stage 1 evaluation runner is `final/estimator_refit_new_weather_2026-11-27/run_eval_modelB_refit4_estimator.py`. It was written for the original machine, so check its paths before running it. It refuses to run if a checkpoint or estimator hash differs from its pins.

Each condition takes hours on a CPU (about 10-25 minutes per episode). Allow 4-6 GB of RAM per evaluation process.

### Tests

```powershell
python -m unittest discover -s ".\YOLO+weather module\tests" -v
python -m unittest discover -s tests -t . -v
```

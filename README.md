# Reinforcement Learning for Autonomous Vehicle Control under Fog and Rain

A camera-based driving system in the [MetaDrive](https://github.com/metadriverse/metadrive) simulator that estimates how bad the weather is from the front camera and adapts its driving to it.

_Last updated: 5 December 2026._

## The system

```
5 cameras -> synthetic fog / rain -> YOLOv8n + front stereo depth -> 64x64 bird's-eye-view grid --+
front-left image -> weather estimator -> caution value c (0 to 1) -------------------------------+--> policy --> steering, throttle / brake
vehicle state (speed, route progress, goal distance) --------------------------------------------+
```

- **Perception.** YOLOv8n detects vehicles in the front-left, left, right and rear views (confidence 0.4). Semi-global matching on the front stereo pair (0.5 m baseline) gives depth. The grid covers 10 m to each side, 17.5 m ahead and 2.5 m behind. Route and lane boundaries come from the simulator map.
- **Weather estimator.** Seven image statistics feed a clear / fog / rain classifier and a per-weather severity regressor, smoothed over time.
- **Stage 1, DAgger (proposed system).** The policy is pre-trained on simulator-derived BEV grids and then trained with Dataset Aggregation on camera-built grids (4 rounds of 12 episodes). Training labels follow a rule: target speed `30 (1 - c/3)` km/h and following gap `10 + 15 c` m.
- **Stage 2, DAgger + PPO.** Proximal Policy Optimization starts from the Stage 1 network (20,480 steps) with an action anchor to the frozen Stage 1 policy and an energy penalty in the reward.
- **Baselines.** Two behaviour-cloning (BC) policies, each trained on five clear-weather demonstration episodes: *BC no traffic* (no surrounding vehicles) and *BC sparse* (traffic density 0.05). Neither receives a caution value.

## Results

50 episodes per system per condition, seeds 32000-32049, traffic density 0.05, at most 1600 steps.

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

Energy is an estimate of positive traction work on a flat road with no regeneration (1100 kg, 0.1 s steps). It is not a battery measurement.

### What the results show

- Stage 1 succeeded more often than both baselines in all six fog and rain conditions (exact McNemar, Holm-corrected p <= 2.4e-4). The clear-weather differences were not significant.
- At severity 1.0, Stage 1 drove about 31% slower and used 41-43% less estimated energy per kilometre than in its own clear-weather runs (seeds where both runs succeeded).
- Stage 2 raised clear-weather success from 64% to 90% (p = 0.0023) and kept 90-92% in fog and rain, where it did not differ significantly from Stage 1. It used more estimated energy than Stage 1 in every condition.

### Is the caution value responsible?

The Stage 1 policy was run with `c` estimated from the image and again with `c` forced to 0, on the same 20 scenarios:

| Run | Success | Max speed (m/s) | Mean speed (m/s) | Wh/km |
|---|---|---|---|---|
| Clear, estimated c | 15/20 | 8.37 | 7.12 | 108.2 |
| Fog 1.0, estimated c | 18/20 | 5.65 | 5.48 | 55.8 |
| Fog 1.0, c = 0 | 15/20 | 8.37 | 7.16 | 106.0 |
| Rain 1.0, estimated c | 18/20 | 5.73 | 5.48 | 57.0 |
| Rain 1.0, c = 0 | 16/20 | 8.37 | 7.44 | 105.8 |

With `c = 0` the speed returned to the clear-weather value although the images still contained fog or rain.

## Scope and limitations

All results come from simulation. Weather changes the camera images only, not road friction or vehicle dynamics. Route, lane boundaries and vehicle state are taken from the simulator. Clear-weather success of Stage 1 is limited, and the weather estimate is weak in light rain. The BC baselines differ from the proposed system in demonstrations, data volume and inputs. The test seeds had been inspected before Stage 2, so its results are exploratory; Stage 2 was trained with an earlier weather estimator than the one used to evaluate it. One training run was made per system, one traffic density was tested, and real-time execution was not assessed.

## Where things are

| What | Path |
|---|---|
| Stage 1 checkpoint | `bev_rl/adaptive/results/camera_dagger_severity/e2e_sevB/best.pt` |
| Stage 1 training | `bev_rl/adaptive/camera_dagger_severity.py` |
| Stage 1 results (350 episodes) | `final/modelB_refit4_confirmatory_50seeds_2026-11-27/` |
| Weather estimator used in evaluation | `final/estimator_refit_new_weather_2026-11-27/estimator_new_weather_v4.json` |
| Stage 2 code | `bev_policy/dagger_ppo.py` |
| Stage 2 checkpoint and training record | `bev_policy/checkpoints/ppo_from_modelB_dagger_v1.zip`, `..._training_record.md` |
| Stage 2 results, clear | `bev_policy/outputs/ppo_from_modelB_dagger_v1_v4_clear_50seed/` |
| Stage 2 results, fog and rain | `bev_policy/outputs/ppo_from_modelB_dagger_v1_v4_fog_rain_50seed/` |
| BC no traffic checkpoint | `bev_policy/checkpoints/bc_clear_fixedcam_5eps.pt` |
| BC no traffic results | `bev_policy/outputs/bc_clear_fixedcam_50seed/` |
| BC sparse checkpoint | `bev_policy/checkpoints/bc_sparse_fixedcam_5eps.pt` |
| Camera rig, weather and detection | `camera/`, `YOLO+weather module/` |
| BEV grid builder | `bev_state/` |

The BC sparse result files and the caution-off episode files behind the tables above are not yet in this repository. `bev_policy/outputs/sparse_BC_005train_50seed/` is an earlier run and is not the source of the BC sparse numbers.

Other folders (`docs/`, `report/`, `trained_models/`, other checkpoints and module READMEs) record earlier stages of the project and may be out of date.

## Setup

Python 3.11, on Windows (the commands below use PowerShell).

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements-lock.txt
```

`requirements-lock.txt` pins the versions used (MetaDrive 0.4.3, CPU PyTorch). `requirements.txt` lists the same main packages without pins.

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

The Stage 1 evaluation runner is `final/estimator_refit_new_weather_2026-11-27/run_eval_modelB_refit4_estimator.py`. It was written for the original machine, so check its paths before running it.

Each condition takes hours on a CPU.

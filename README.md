# CAB-Drive: Reinforcement Learning for Autonomous Vehicle Control under Fog and Rain with Camera-Estimated Caution

A camera-based driving system in the MetaDrive simulator (v0.4.3). Five cameras feed an object detector and front stereo depth; the detected vehicles are drawn into a bird's-eye-view (BEV) grid on top of the route and road boundaries from the simulator's HD map. A caution value is estimated from the front camera image and given to the driving policy. The policy is trained with DAgger and refined with PPO.

Status: research record (December 2026). Every number below is recomputed from the episode files committed here by `final/extra_experiments_2026-12/audit_paper_numbers.py`; its output, `final/extra_experiments_2026-12/audit_numbers.md`, is the reference table.

## Research question

Weather-aware driving controllers are usually given the weather by the simulator. A deployed vehicle only has its sensors. Can a caution value estimated from camera images stand in for the weather label, and what behaviour does it produce?

No safety claim is made. Weather changes only the camera images in this simulator (road friction is fixed), so success does not depend on severity; the measured effect of the caution value is a change in speed and estimated energy.

## The system

```
5 cameras -> synthetic fog / rain -> YOLOv8n (4 views) + front stereo depth -> vehicle boxes --+
HD map (route centreline, road boundaries) --------------------------------> 64x64 BEV grid ---+
front-left image -> weather estimator -> caution value c (0 to 1) -----------------------------+--> policy --> steering, throttle / brake
ego state (speed, route completion, distance to goal) -----------------------------------------+
```

- **Cameras and weather.** Five RGB cameras at 1.4 m height, pitched 5 degrees down: a front-left / front-right stereo pair (0.5 m baseline), left, right and rear (`YOLO+weather module/manual_drive_stereo_yolo_weather.py`). Fog and rain are applied to the images only (`YOLO+weather module/weather/weather_utils.py`): fog uses Beer-Lambert attenuation over a ground-plane depth prior; rain adds streaks, veiling, wet-road darkening and lens droplets. The stereo pair gets the same weather sample. Vehicle dynamics are unchanged and wheel friction is fixed at 0.9.
- **Perception.** YOLOv8n (`weights/yolov8n.pt`, image size 640, confidence 0.4) runs on four views: front-left, left, right and rear. The front-right camera is used only as the stereo partner. Semi-global matching (OpenCV StereoSGBM) on the front pair gives depth.
- **BEV grid** (`bev_state/assembler.py`, `bev_state/camera_grid_builder.py`). 64 x 64 cells covering 20 m across and 20 m along the road (17.5 m ahead, 2.5 m behind), about 0.31 m per cell. Values: unknown -1, free 0, route 0.5, road boundary 0.8, ego 0.9, vehicle 1.0. Only vehicles come from the cameras. `CameraGridBuilder` corrects their positions (side cameras are point-reflected, a fitted affine correction per camera group, a fixed 2.0 m x 4.9 m footprint, duplicate removal), and the route and road-boundary layers come from the HD map (`bev_rl/adaptive/spec_bev.py`).
- **Ego state.** Six values are computed (speed, route completion, lateral offset, heading error, curvature ahead, distance to goal); a fixed mask zeroes lateral offset, heading error and curvature, so the policy uses speed, route completion and distance to goal.
- **Weather estimator** (`bev_rl/adaptive/severity_estimator.py`, `bev_rl/adaptive/visibility_sensor.py`). Seven image statistics of the weathered front-left frame feed a softmax clear / fog / rain classifier and one ridge severity regressor per weather type. Class probabilities and the caution value are smoothed over time (EMA 0.15). The deployed "v4 threshold" rule labels a frame fog if P(fog) > 0.5, rain if P(rain) > 0.5, and clear otherwise; caution c is the predicted severity of that type, and 0 in clear weather. Version used everywhere: `final/estimator_refit_new_weather_2026-11-27/estimator_new_weather_v4.json` (fitted on 57,239 frames).
- **Policy** (`bev_policy/model.py`, `BEVScalarPolicy(1, 6, 1)`). CNN on the BEV grid (128 features), MLP on the ego state (32), a 16-unit branch for c, and a 128-unit head with two tanh outputs [steering, throttle/brake].
- **Stage 1, DAgger** (`bev_rl/adaptive/camera_dagger_severity.py`, a wrapper around `bev_rl/adaptive/camera_dagger.py`). The teacher is privileged: MetaDrive's IDM plus a predictive safety layer and curve guard that read simulator state (`bev_rl/adaptive/safe_teacher.py`), with target speed 30(1 - c/3) km/h and following distance 10 + 15c m (`bev_rl/adaptive/caution.py`). Training weather: clear (twice per cycle), fog 0.3 / 0.8 / 1.0, rain 0.2 / 0.6 / 1.0; fog 0.6 and rain 0.3 are never seen in training. 12 episodes per round on scenarios 2000-2999, 600-step episodes, traffic density 0.05. Training uses the true severity as c; testing uses the image estimate. The selected checkpoint is from round 3. It was warm-started from `bev_rl/adaptive/runs/caut_a/best.pt`, which is not in the repository (`runs/` is not tracked).
- **Stage 2, DAgger + PPO** (`bev_policy/dagger_ppo.py`, `bev_policy/ppo.py`; checkpoint `ppo_from_modelB_dagger_v4_rs001`). The PPO actor is initialised to reproduce the Stage 1 network exactly (checked before training) and is anchored to a frozen copy of it by an action MSE term (coefficient 10). gSDE exploration, 20,480 steps (40 rollouts of n_steps 512), batch 64, 2 epochs, learning rate 1e-5, target KL 0.005, reward scale 0.01, training seed 20261219. Each training episode draws one of the seven evaluation conditions, uses a scenario in 10000-29999 and stops at 600 steps. The reward is the MetaDrive reward of the project specification with a target speed of 30(1 - c/3) km/h from the estimated c and a mechanical-energy penalty (`bev_rl/reward.py`). Settings: `bev_policy/checkpoints/ppo_from_modelB_dagger_v4_rs001.json`.
- **Baselines.**
  - Two behaviour-cloning policies, each trained on five clear-weather demonstration episodes (one held out for validation) driven by IDM, one with no traffic and one with sparse traffic (density 0.05), without caution input (`bev_policy/collect_demos.py`, `bev_policy/train_bc.py`, protocol in `bev_policy/BASELINE_REFIT_PROTOCOL.md`).
  - A privileged IDM reference (`final/extra_experiments_2026-12/idm_baseline.py`): lead-vehicle gap and speed and the route lanes come from simulator ground truth; pure-pursuit steering. The "capped" variant sets its desired speed to 30(1 - c/3) km/h using the same v4 estimator on the weathered front-left image; the "no cap" variant always uses 30 km/h.
  - Stage 1 with its caution input overridden: fixed c = 0.5, c = 0, or the true severity ("oracle") (`final/extra_experiments_2026-12/run_modelB_caution.py`, `final/results/caution0_ablation_40eps/run_caution0.py`).

## Evaluation protocol

- 7 conditions: clear; fog 0.3 / 0.6 / 1.0; rain 0.3 / 0.6 / 1.0.
- 50 episodes per system per condition, seeds 32000-32049, identical across systems (paired). Traffic density 0.05, at most 1600 steps (160 s). These seeds were also used in earlier PPO evaluations, so they are not a blind holdout.
- Outcomes: success (destination reached), collision, off-road, time-out. A hard brake is a deceleration above 2 m/s^2 within one 0.1 s step.
- Energy is an estimate of positive traction work on a flat road (1100 kg, Cd 0.23, 2.22 m^2, Crr 0.01; no drivetrain loss, regeneration or slope), `bev_rl/energy.py`. It is not a battery measurement.
- Statistics: exact McNemar on paired successes with Holm correction (`final/extra_experiments_2026-12/task_c_compare.py`); Wilcoxon signed-rank for paired speed and energy; Wilson 95% intervals for success rates.

## Results (success %, 50 episodes each)

| Condition | DAgger | DAgger + PPO | Fixed c = 0.5 | IDM (capped, privileged) |
|---|---|---|---|---|
| Clear | 64 | 88 | 88 | 96 |
| Fog 0.3 | 82 | 90 | 88 | 98 |
| Fog 0.6 | 92 | 92 | 88 | 92 |
| Fog 1.0 | 94 | 96 | 90 | 96 |
| Rain 0.3 | 80 | 94 | 88 | 98 |
| Rain 0.6 | 94 | 94 | 88 | 94 |
| Rain 1.0 | 94 | 96 | 88 | 96 |
| **Pooled** | **85.7** | **92.9** | **88.3** | **95.7** |

Per-condition values, confidence intervals, speeds, energy and brake counts for every system: `final/extra_experiments_2026-12/audit_numbers.md`.

Main findings:

- **Caution drives the speed response.** DAgger's mean speed falls from about 6.5 m/s at severity 0.6 to about 5.5 m/s at 1.0 in fog and rain (all episodes; per-condition values in `audit_numbers.md`). With c forced to 0 and the degraded images unchanged, its maximum speed returned to the clear-weather value (8.37 m/s) in fog 1.0 and rain 1.0 (seeds 32000-32019, 40 episodes; paired Wilcoxon, Holm p < 0.001; `final/results/caution0_ablation_40eps/results_ablation.md`).
- **Success does not depend on severity here.** A constant c = 0.5 reaches 88.3% pooled (309 of 350), with speed 6.45-6.67 m/s and 71.8-73.2 Wh/km in every condition. Six seeds account for all 41 failures.
- **Energy at severity 1.0** (fog / rain): DAgger 55.2 / 56.6, PPO 58.2 / 59.0, constant 71.8 / 73.2 Wh/km, i.e. 19-23% lower for the adaptive policies.
- **PPO** raises pooled success from 85.7% to 92.9% (25 seeds gained, 0 lost; 23 of the 25 in clear, fog 0.3 and rain 0.3) and cuts hard brakes from 3.2 to 1.4 per episode. In clear weather it drives faster (8.0 m/s) and uses 26% more estimated energy than a constant policy (91.8 vs 72.8 Wh/km). We read its gain as better driving, not a weather effect.
- **IDM** (privileged) reaches 95.7%, above both learned policies. Without the speed cap it shows no weather response (96.0%, 7.55 m/s).
- **BC baselines** reach 32-54% and mostly fail by leaving the road. DAgger is 36-60 points above them in degraded weather.
- **Oracle caution** (true severity) at rain 0.3 matched estimated caution (80%). This was run in that one condition only.

## Limitations

- Simulation only; weather alters images, not dynamics or friction. One simulator, synthetic weather.
- The road layout in the BEV grid comes from the HD map, not from the cameras; only vehicles are camera-derived. The DAgger teacher and the IDM reference read simulator ground truth.
- The speed response imitates a hand-written teacher rule.
- PPO: one training seed, trained on the evaluation conditions (different scenarios). The PPO and DAgger results come from different evaluation harnesses (`bev_policy/dagger_ppo.py` vs `final/estimator_refit_new_weather_2026-11-27/run_eval_modelB_refit4_estimator.py`), with different weather noise streams. Re-running PPO inside the DAgger evaluator reproduced its success for clear (88%) and rain 0.3 (94%) only; the other five conditions were not re-run.
- The evaluation seeds 32000-32049 were inspected in earlier PPO evaluations.
- The BC baselines differ in data, inputs and evaluator (their evaluator, `bev_policy/evaluate.py`, masks the BEV grid beyond a weather-dependent visibility horizon). They do not isolate weather conditioning.
- The no-cap IDM's 50 runs are copied across all seven conditions, because it does not see the weather.
- The estimator is weak for light rain: type recall 0.57 and mean c 0.17 against a true 0.3 at rain 0.3 (`final/estimator_refit_new_weather_2026-11-27/heldout_report_attempt4.md`).
- Energy is a model estimate, not a battery measurement.
- Related weather-aware RL controllers use supplied weather and other simulators, so they are not compared.

## Where things are

| What | Path |
|---|---|
| Stage 1 training code | `bev_rl/adaptive/camera_dagger_severity.py`, `bev_rl/adaptive/camera_dagger.py` |
| Stage 1 checkpoint (SHA-256 5ccc3def...8b) | `bev_rl/adaptive/results/camera_dagger_severity/e2e_sevB/best.pt` |
| Stage 1 evaluator | `final/estimator_refit_new_weather_2026-11-27/run_eval_modelB_refit4_estimator.py` (uses `final/code/pipeline.py`) |
| Stage 1 results (350 episodes) | `final/modelB_refit4_confirmatory_50seeds_2026-11-27/` |
| Estimator (SHA-256 4d61d82d...35) and its held-out report | `final/estimator_refit_new_weather_2026-11-27/estimator_new_weather_v4.json`, `heldout_report_attempt4.md` |
| Stage 2 code | `bev_policy/dagger_ppo.py`, `bev_policy/ppo.py` |
| Stage 2 checkpoint (SHA-256 226ac082...2d) and settings | `bev_policy/checkpoints/ppo_from_modelB_dagger_v4_rs001.zip`, `.json`, `_monitor.csv`, `_console.log`, `_snapshots/` |
| Stage 2 results | `bev_policy/outputs/ppo_v4_rs001_*` |
| PPO in the DAgger evaluator | `bev_policy/outputs/ppo_in_daggerharness_*` |
| IDM, fixed caution, oracle | `bev_policy/outputs/idm_capped_*`, `idm_nocap_*`, `fixedc05_*`, `oracle_rain_0.3` |
| Caution forced to 0 (40 episodes) | `final/results/caution0_ablation_40eps/` |
| Extra-experiment code, audit and tables | `final/extra_experiments_2026-12/` (`audit_numbers.md` is the reference table) |
| BC checkpoints and results | `bev_policy/checkpoints/bc_*_fixedcam_5eps.pt`, `bev_policy/outputs/bc_*_fixedcam_50seed/` |
| Energy model | `bev_rl/energy.py` |

`bev_policy/outputs/` is git-ignored; result folders were added with `git add -f`.

## Repository map

Folders used for the results above are marked **(used)**. The rest record earlier stages of the project; they are kept because earlier reports cite them by path, and they are not used for the numbers above.

| Folder | What the code does |
|---|---|
| `YOLO+weather module/` **(used)** | Camera rig, weather augmentation (`weather/`), YOLO helpers (`yolo/`), stereo depth (`stereo_depth/`), manual-drive and logging tools, benchmarks and tests. `bev_policy` and `bev_state` add this folder to `sys.path`. The monocular-depth scripts are marked legacy. |
| `camera/` | Five-camera capture prototype: saves synchronised frames and front stereo depth (`multi_camera_drive.py`). |
| `bev_state/` **(used)** | BEV grid and ego-state assembly (`assembler.py`), camera grid corrections (`camera_grid_builder.py`), live visualiser. |
| `bev_policy/` **(used)** | Policy network, perception path, MetaDrive settings, BC data collection / training / evaluation, PPO environment, DAgger-initialised PPO (`dagger_ppo.py`, `continue_dagger_ppo.py`), checkpoints, results and earlier PPO weather-study scripts (`train_ppo.py`, `run_*.ps1`). |
| `bev_rl/` | Energy model **(used)**, telemetry, paired statistics, and an earlier clear-weather PPO pipeline (`env.py`, `policy.py`, `reward.py`, `evaluate.py`). |
| `bev_rl/adaptive/` | Weather estimator, teacher and Stage 1 DAgger **(used)**; also the earlier work: camera-free teacher environment, caution and degradation studies, camera-geometry calibration, perception and retention measurements, pose-error studies, diagnostics, video recorders, run queues (`queue_*.sh`), pre-registrations and results. |
| `final/` | Evaluation pipeline and Stage 1 evaluator **(used)**, estimator refits (attempts 1-4), the 350-episode Stage 1 run, extra experiments of December 2026 **(used)**, the caution-0 ablation **(used)**, and earlier work: a visibility-masked BEV study (`final/code/`), perception benchmarks, a 1,400-episode expanded evaluation (2026-11-23), a stock-IDM run. |
| `baseline/bc_metadrive/` | A standalone early behaviour-cloning prototype with its own README. |
| `report/` | Earlier reports, figure and table scripts, architecture diagrams, and an earlier severity-adaptive paper (`report/paper_severity/`). |
| `docs/` | Project history: status index, repository and function maps, clean-up log, Phase 3 notes. |
| `tests/` | Unit tests for the BEV state, BC, PPO compatibility, metrics and the energy model. |
| `tools/cleanup/`, `repository_tools/` | Backup, reference, path and checkpoint checks; scripts that gathered models into `trained_models/` (only its name mapping is tracked). |
| `weights/` | `yolov8n.pt`. |

## Setup and running

Python 3.11 on Windows (PowerShell).

```
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

`requirements-lock.txt` pins the versions used, including the CPU builds `torch==2.13.0+cpu` and `torchvision==0.28.0+cpu`, which are served by the PyTorch CPU index, not PyPI. `requirements.txt` lists the packages without versions. Run every command below from the repository root.

Stage 2, one condition (`--estimator-type` must be given, because the default is an older estimator):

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

Other options: `--policy dagger` runs the Stage 1 network in this harness; `--caution-mode off`, `--caution-source oracle` or `noisy` change the caution input; `--video-dir` saves camera / BEV videos.

Stage 1, one condition:

```
python final/estimator_refit_new_weather_2026-11-27/run_eval_modelB_refit4_estimator.py `
  --model B --seeds 32000-32049 --conds "fog:0.3" --out final/my_stage1_run
```

Stage 2 training with the settings used (the script's defaults differ for the estimator, anchor coefficient, reward scale and seed):

```
python -m bev_policy.dagger_ppo train `
  --estimator-type v4_threshold `
  --sensor-weights final/estimator_refit_new_weather_2026-11-27/estimator_new_weather_v4.json `
  --anchor-coef 10 --reward-scale 0.01 --seed 20261219 --timesteps 20000 `
  --output bev_policy/checkpoints/my_ppo_run
```

Recompute the result tables from the committed CSVs (no simulator needed):

```
python final/extra_experiments_2026-12/audit_paper_numbers.py
```

One episode usually takes 10-25 minutes on a CPU (some take over an hour), so a 50-episode condition takes many hours; allow 4-6 GB of RAM per process. Tests:

```
python -m unittest discover -s ".\YOLO+weather module\tests" -v
python -m unittest discover -s tests -t . -v
```

The GitHub Actions workflow (`.github/workflows/verify.yml`, Windows, Python 3.11) installs `requirements.txt`, rejects merge-conflict markers, compiles every tracked Python file, checks the runtime imports and three command-line entry points, and runs the stereo self-test and the YOLO-weather tests.

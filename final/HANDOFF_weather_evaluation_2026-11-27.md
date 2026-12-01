# Handoff: weather evaluation of Model B (DAgger) and baselines (updated 2026-12-01; Model B run complete)

## 0. One-paragraph summary
Model B (DAgger policy with an image-estimated weather caution) is the PROPOSED method. It is evaluated in MetaDrive 0.4.3, density 0.05, 1,600-step cap, 7 weather conditions (clear; fog 0.3/0.6/1.0; rain 0.3/0.6/1.0). The policy was not retrained. Its severity estimator was refit on the current weather module (attempt 4, label **B_refit4**) and a confirmatory run on **seeds 32000-32049** (350 episodes) is the main result. Teammates run the baselines on the SAME seeds.

## 1. The confirmatory run (use this for the paper)
| Item | Location |
|---|---|
| Run folder | `final/modelB_refit4_confirmatory_50seeds_2026-11-27/` (`episodes/*.json`, one file per episode; `episodes_raw.csv`) |
| Tables | `results_tables.md` in the run folder; regenerate with `make_results_tables.py` (complete seeds only) |
| Policy | `bev_rl/adaptive/results/camera_dagger_severity/e2e_sevB/best.pt` (SHA-256 `5ccc3def...a8b`) |
| Estimator | `final/estimator_refit_new_weather_2026-11-27/estimator_new_weather_v4.json` (SHA-256 `4d61d82d...435`) |
| Run script | `final/estimator_refit_new_weather_2026-11-27/run_eval_modelB_refit4_estimator.py` (pins in `checkpoint_sha256_refit4.json`) |
| Pre-registration and run record | `PREREGISTRATION_attempt4.md` in the same folder |

**FINAL (2026-12-01): the run is complete. 50 of 50 seeds x 7 conditions = 350 episodes, no episode left without a result** (finished 2026-12-01 04:34 local). The first attempts failed on the scenario-range error recorded in `PREREGISTRATION_attempt4.md`; they produced no results (`failed_runs_report.md`). Use `results_tables.md` and `summary_by_model_condition.csv`.

Per-step traces were NOT saved for this run (only the episode summary row).

## 2. How to resume or run on another laptop
1. Clone, check out this branch, create a venv: Python 3.11, `metadrive-simulator==0.4.3`, torch (CPU is enough), stable-baselines3, ultralytics, opencv-python, scipy, psutil (versions used: see `requirements-lock.txt`; torch 2.13.0+cpu, ultralytics 8.4.115, numpy 2.4.6).
2. `weights/yolov8n.pt` is not in git; Ultralytics downloads it. SHA-256 used here: `f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36`. Check that yours matches.
3. From the repository root (PowerShell):
   ```
   $env:BEV_PY = "<path to venv python.exe>"
   $env:EVAL_PROFILE = "refit4"
   & $env:BEV_PY final/expanded_weather_eval_50seeds_2026-11-23/infra/eval_queue.py --workers 1
   ```
   Finished episodes are never repeated. Seed-major order, so a cut-off still leaves complete seeds. A SHA-256 mismatch aborts the run.
4. RAM: 4-6 GB per worker. An 8 GB laptop = 1 worker. About 25 min per episode per worker on the owner's laptop with 2 workers.
5. Two machines must NOT run the same (model, condition, seed). Agree on a seed split first, and do not resume while the owner's laptop is still running.
6. The `*.ps1` and `priority_controller*.py` files are run records and contain `D:\bev_Fresh\...` paths; they are not needed to resume.

## 3. Running baselines on the same seeds (required for a paired comparison)
- Seeds **32000-32049**, density 0.05, horizon 1600, the same 7 conditions, the same weather module.
- MetaDrive rejects seeds outside `[start_seed, start_seed + num_scenarios)`; the repo default is `[10, 10010)`. The Model B script wraps `bev_policy.runtime.make_env` with `num_scenarios=40000`. A baseline script needs the equivalent change for whatever builds its environment.
- Use the intended checkpoints. The earlier Model A run used `ppo_bev_adaptive_safety_v1.zip`, not `ppo_bev_adaptive_v2.zip`.
- Evaluation setups differ between models (`final/expanded_weather_eval_50seeds_2026-11-23/config/differences_between_models.md`). In particular, Model A and the BC models' BEV is given the weather's visibility horizon (privileged information), while Model B estimates weather from the camera image. State this in the paper.
- Send back the per-episode files, not only summary tables.

## 4. Estimator history (report ALL four attempts)
| Attempt | Fresh held-out scenes | Result |
|---|---|---|
| 1 | 8200-8207 | G1 and G3 failed (clear recall 0.93; 6.6% false caution on clear) |
| 2 | 8300-8307 | G2 failed (rain 0.3 bias -0.23) |
| 3 | 8500-8507 | G2 failed by 0.01 (rain 0.3 bias -0.16, limit 0.15) |
| 4 | 8600-8607 | All gates passed (`heldout_report_attempt4.md`) |

Disclose: the attempt-4 decision threshold was chosen by cross-validation on all 60 earlier scenes, which included attempt-3 held-out scenes. Gates were then evaluated only on fresh scenes. Light rain stays weak: rain 0.3 recall 0.57, mean estimate 0.17.

## 5. What can and cannot be claimed (final 50 seeds)
- **Numbers, fog and rain at 0.6 and 1.0 against clear:** max speed 16-32% lower (all seeds); energy per trip 25-43% lower, hard brakes per km 43-71% lower, trip time 21-44% longer (both-success pairs); success 92-94% (clear: 64%).
- **Light rain (0.3):** energy per trip is 3% HIGHER than clear (uncorrected p about 0.05); claim no energy saving there.
- **Supported:** Model B slows down as fog or rain gets heavier (same-seed mean and max speed, energy per km). Light rain (0.3) shows only a small mean-speed change and no max-speed change.
- **Report both** max speed and mean speed. The mean-speed comparison on pairs where both episodes succeeded is a post-hoc filter; say so.
- **Clear weather is a limitation:** success is lower than in fog and rain, mainly through stalls (timeouts). Caution is exactly 0 there, so the old and new estimator give the same behaviour. Keep the clear column in the tables.
- **Not supported:** no safety (crash rate) improvement claim; no superiority claim until baselines are compared on the same seeds; the effect is not yet causally attributed to the caution input (the ablation was stopped after a few seeds).
- Energy is estimated (positive-traction work, flat road, no regeneration).
- A driving score is not reported (owner's decision).
- Decide the primary metrics and comparisons BEFORE looking at the baseline results. Suggested tests: exact McNemar for success and crash on paired seeds, Wilcoxon for speed and energy, Holm correction, Wilson 95% intervals.

## 6. Earlier and stopped runs (not part of the confirmatory result)
| Folder under `final/` | State |
|---|---|
| `expanded_weather_eval_50seeds_2026-11-23/` | Four models with the ORIGINAL estimator, seeds 5200-5209 and 6040 onwards; stopped at 725 episodes. Summary files and `episodes_raw.csv` are in git; the per-episode JSON files stay on the owner's laptop. The original estimator reads rain as mostly clear. |
| `modelB_caution_ablation_2026-11-27/`, `modelB_rain_oracle_test_2026-11-27/`, `modelA_speedcap_control_2026-11-27/`, `modelB_refit_estimator_eval_2026-11-27/` | Stopped or never completed; not committed. |
| `modelB_refit4_confirmatory_50seeds_2026-11-27/_unused_seed5200_test/` | One aborted episode, excluded from all results. |

## 7. Do NOT
- Retrain or edit the models, the weather module, perception or preprocessing.
- Overwrite or delete `episodes/*.json`, the estimator files or the pin files.
- Tune the estimator on held-out data, or leave the failed attempts out of the paper.

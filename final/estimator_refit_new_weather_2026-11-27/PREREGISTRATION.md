# Pre-registration: refit of the image-severity estimator on the CURRENT weather module (written 2026-11-27, BEFORE any feature was collected or fitted)

## Why
In the expanded evaluation (2026-11-23..) Model B's estimator (`estimator.json`, fitted 2026-11-16) classified rain as clear in almost all steps (rain 1.0: 6% of steps rain, mean c = 0.03) and underestimated fog 0.3 / 0.6, although its own held-out check of 2026-11-16 reported rain 1.0 recall 1.0. `weather/weather_utils.py` was last modified 2026-11-18, after the fit. Hypothesis (untested): the estimator is mismatched to the current weather generator.

## What is refitted, and what is not
- Refitted: ONLY the estimator (`SeverityEstimator` JSON: softmax kind classifier + one ridge level regressor per kind) on the 7 existing image features (`visibility_sensor.features`) of the weathered front-left frame produced by the CURRENT `weather.weather_utils` (with `fast_weather.install()`, as in the live pipeline).
- Unchanged: the Model B policy `e2e_sevB/best.pt` (no retraining, no fine-tuning), the fitting recipe `severity_estimator.fit_model` (imported, not edited), its hyper-parameters (LAM_CLS 1e-2, LAM_REG 1.0, EMA alpha_p = alpha_c = 0.15), the probe set (fog 0.45, fog 0.6, rain 0.3, rain 0.45 never enter a fit), the weather module, perception.
- The OLD `estimator.json` is never overwritten. The new file is `estimator_new_weather.json` in this folder. The model with the new estimator is called **Model B (refit estimator)**; the original evaluation of Model B keeps its own label.

## Data
- Clear driving episodes (MetaDrive IDM agent, density 0.05, horizon 600 steps), raw front-left frames captured after step t (t >= stride), then pushed through the live weather call (seed `20261114 + global_seed*100003 + t`) for all 11 conditions: clear; fog 0.3 / 0.45 / 0.6 / 0.8 / 1.0; rain 0.2 / 0.3 / 0.45 / 0.6 / 1.0. Same raw frame for every condition (paired).
- FIT scenes: seeds 8100-8123 (24), stride 5. HELD-OUT scenes: seeds 8200-8207 (8), stride 2, never fitted. Both blocks are disjoint from the evaluation seeds (5200-5209, 6040-6079) and from every seed block named in the repository (checked by grep 2026-11-27).
- Non-probe conditions only enter the fit. One fit. No tuning on held-out data. No second attempt.

## Acceptance gates on the HELD-OUT scenes (per-frame, unfiltered), fixed now
- G1  kind recall >= 0.95 for every held-out condition with level >= 0.6 (fog 0.6, 0.8, 1.0; rain 0.6, 1.0) and clear specificity >= 0.95.
- G2  |mean c_hat - c_true| <= 0.15 for every non-clear condition with level >= 0.3 (probes included).
- G3  clear frames with c_hat > 0.05 <= 5%.
Reported but not gating: rain 0.2, fog 0.3 kind recall, per-condition MAE, the old estimator on the same held-out frames (for comparison).

## Decision rule
- All gates pass -> evaluate Model B (refit estimator) on the full matrix: 7 conditions x 50 seeds (5200-5209, 6040-6079), same protocol as the other four models, in a separate output folder.
- Any gate fails -> the refit evaluation is NOT run automatically; the failure is reported (it would show that the 7 existing image features cannot separate the current weather, a limitation of the estimator design, not something to fix by tuning).

## Honest scope
The refit estimator is evaluated on levels it was fitted on (fog 0.3, rain 0.6, fog/rain 1.0) and on probes it never saw (fog 0.6, rain 0.3). The paper must say which is which.

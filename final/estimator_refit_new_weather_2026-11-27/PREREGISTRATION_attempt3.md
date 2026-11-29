# Pre-registration, ATTEMPT 3 (LAST) of the estimator refit (written 2026-11-27 evening, BEFORE any attempt-3 data was collected)

## Deviation, stated openly
PREREGISTRATION.md said one attempt; PREREGISTRATION_attempt2.md said "no attempt 3". Attempt 1 failed G1/G3 (clear recall 0.93, 6.6% false caution); attempt 2 failed G2 (rain 0.3 bias -0.23, rain 0.2 not detected). The user (Model B owner, deadline 2026-11-30 evening) asked for a stronger result. Attempt 3 is the last: after it, whatever the outcome, no further estimator attempt. The paper reports all three attempts.

## What was done on DEVELOPMENT data before this pre-registration (so the reader can judge)
Using ONLY already-collected features (scenes 8100-8123, 8200-8207, 8400-8411; 44 scenes, 51,128 frames) and 5-fold leave-scenes-out cross-validation, I compared linear / quadratic / gradient-boosted / MLP kind classifiers and a decision threshold on a balanced multinomial logistic (the original recipe). Findings: non-linear models do not help clear specificity (all about 0.91-0.94); the balanced linear model is as good for rain; the clear false positives are scene-dependent (up to 37% of clear frames in one scene). A threshold on P(weather) trades clear specificity against light rain: tau 0.5 -> clear 0.935, rain 0.2 0.71, rain 0.3 0.98; tau 0.7 -> clear 0.975, fog 0.3 1.00, rain 0.2 0.58, rain 0.3 0.94, rain 0.45/0.6 1.00. tau = 0.7 is chosen from this table, once, now. Scenes 8300-8307 (seen in attempt 2) are not used in any fit.

## Attempt-3 estimator (frozen now)
- Fit: `bev_rl.adaptive.severity_estimator.fit_model` imported UNCHANGED (original recipe: class weight 1/n_class, LAM_CLS 1e-2, LAM_REG 1.0), on the 44 development scenes, probes (fog 0.45, fog 0.6, rain 0.3, rain 0.45) never fitted. One fit.
- Decision rule (the ONE change versus the original estimator): weather is detected iff (1 - P_clear) > tau, tau = 0.7; if detected, kind = argmax over fog/rain and c = predicted level of that kind; otherwise kind = clear, c = 0. In the live filter the rule is applied to the EMA-filtered probabilities (alpha 0.15, as before). Implemented in a copy of the run script as a subclass of the unchanged `SeverityEstimator`.
- Model B policy, features, EMA constants, perception, weather module: unchanged.

## Fresh held-out
Scenes 8500-8507, stride 2, density 0.05, horizon 600; never seen, never fitted, not used for the tau choice.

## Gates (identical to attempts 1-2), per frame, unfiltered, with the tau rule
G1 kind recall >= 0.95 for fog 0.6/0.8/1.0 and rain 0.6/1.0, and clear specificity >= 0.95. G2 |mean c_hat - c_true| <= 0.15 for non-clear levels >= 0.3 (probes included). G3 clear frames with c_hat > 0.05 <= 5%.
Reported, not gating: rain 0.2, fog 0.3, per-condition MAE, live-filter recall, attempt-1 estimator on the same frames.

## Decision rule
All gates pass -> evaluate "Model B (refit estimator v3)" = label B_refit3 on clear, fog 0.3/0.6/1.0, rain 0.3/0.6/1.0 x seeds 5200-5209 (10 seeds, 70 episodes; seed-major so a cut-off is paired), compared with the main-evaluation episodes of A, BC clear, BC sparse and original Model B on the same seeds. Any gate fails -> no evaluation; reported as the third failure; rain remains out of scope.

## AMENDMENT 2026-11-27 (written before any attempt-3 gate result or evaluation episode exists)
By the user's decision the Model B (refit estimator v3) evaluation is NOT run on seeds 5200-5209. It is the confirmatory run: seeds 32000-32049 (50 seeds, supplied by the user, disjoint from every earlier seed), 7 conditions (clear; fog 0.3/0.6/1.0; rain 0.3/0.6/1.0) = 350 episodes, density 0.05 (Model B was trained, validated and selected at 0.05 only), horizon 1600, seed-major order so any cut-off leaves complete paired seeds. Only Model B is run on these seeds (user instruction); baselines on these seeds, if run, are run by others with the same script and protocol. The run has priority over the ablation, the speed-cap control and every other queue. The gates, the tau rule and the decision rule above are unchanged.
If the gates fail, the user's priority (the 50-seed run) still stands: the fallback is decided and written down BEFORE the run starts and the run is labelled "gates failed" in every table.

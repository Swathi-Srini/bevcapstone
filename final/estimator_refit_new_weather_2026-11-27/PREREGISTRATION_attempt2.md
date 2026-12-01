# Pre-registration, ATTEMPT 2 of the estimator refit (written 2026-11-27 ~14:50 local, BEFORE any attempt-2 feature was collected or fitted)

## Deviation from PREREGISTRATION.md (stated openly)
PREREGISTRATION.md said "one fit, no second attempt". Attempt 1 failed G1 (clear recall 0.93) and G3 (6.6% false caution on clear), so the Model B (refit) evaluation was NOT run.
On 2026-11-27 the user (project owner, Model B owner) asked for a second attempt because the deadline is 2026-11-30 and Model B is the proposed method.
The paper MUST report both attempts (attempt 1: failed gates, numbers in heldout_report.md; attempt 2: this file). Attempt-1 held-out scenes (8200-8207) were SEEN while diagnosing attempt 1, so they are not used for any attempt-2 gate.

## What changes (only these)
1. More data: FIT = attempt-1 fit scenes 8100-8123 + attempt-1 held-out scenes 8200-8207 (now training data) + NEW fit scenes 8400-8411 (stride 5). Probes are still never fitted.
2. Class weight: clear frames get weight x3. The recipe in `severity_estimator.fit_model` weights each class by 1/n_class; attempt 2 multiplies the clear weight by 3 using the same imported `fit_softmax` / `fit_ridge`; nothing else changes. Reason: attempt 1's failures were clear frames called rain (G1/G3). Expected cost, stated in advance: light rain (0.2-0.3) will be detected even less often.
Unchanged: Model B policy, features, LAM_CLS, LAM_REG, EMA 0.15, probe set, weather module, perception.

## Fresh HELD-OUT
Scenes 8300-8307 (stride 2, density 0.05, horizon 600), never seen, never fitted. Disjoint from all evaluation seeds and every earlier block.

## Gates (identical to attempt 1), fresh held-out, per frame, unfiltered
G1 kind recall >= 0.95 for fog 0.6/0.8/1.0 and rain 0.6/1.0, and clear specificity >= 0.95. G2 |bias| <= 0.15 for non-clear levels >= 0.3. G3 clear frames with c_hat > 0.05 <= 5%.

## Decision rule
All pass -> evaluate "Model B (refit estimator v2)" on 7 conditions x 15 seeds (5200-5209, 6040-6044; the same seeds as the ablation), separate folder, label B_refit2.
Any gate fails -> not evaluated, reported as a second failure; one attempt only, no attempt 3. Model B is then reported with the original estimator plus the ablation.

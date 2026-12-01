# Feasibility and scope decisions (2026-11-19)

## What the acceptance criteria ask vs what the measured compute allows
| Criterion | Status | Why |
|---|---|---|
| 1 Working visibility-adaptive policy | feasible by REUSE | the caution-conditioned network (historical Model B/C weights, `camera_dagger_severity/e2e_sevB/best.pt`) is a plug-in design: its behaviour depends on one scalar input. Needs a visibility-derived scalar, not retraining. |
| 2 Verified end-to-end pipeline | feasible | components run (benchmark); need new frozen manifest + 3 pilot episodes (clear/fog/rain) |
| 3 Pilot clear/fog/rain episodes | feasible (~30-45 min) | |
| 4 A NEW trained + validated adaptive checkpoint | **NOT feasible in time** | each DAgger/PPO step needs the full camera pipeline (0.6-2.4 s/step on 12 CPU cores, no GPU). >= 4 rounds x 12 episodes + validation ~ 10-15 h before any evaluation. |
| 5-6 Matched baseline + paired evaluation under the NEW weather | feasible at reduced size | 10 paired seeds x 3 conditions x 2 arms = 60 episodes ~ 8-10 h with 3 workers (estimate from measured s/step; to be re-measured in the pilot) |
| 7-8 Per-episode data, statistics, energy | feasible | existing analysis scripts reused unchanged |
| 9 Diagrams, 10 paper, 11 learning guide | feasible, parallel to compute | |

## Decisions
1. **Policy under test = existing trained caution-conditioned network, re-validated under the NEW weather.** It is not retrained. Its behaviour was learned from a privileged teacher whose target speed and gap depend on caution (30(1-c/3) km/h; 10+15c m), so the adaptation is imitation-learned, not hard-coded at inference; the teacher rule itself is a design choice and is stated as such.
2. **Visibility signal for the final method = image-derived.** A small regressor maps the seven image statistics of the weathered front-left frame to a visibility-derived caution `c_vis` (defined from the configured analytic horizon v of the new weather model: c_vis = clip((30 - v)/28, 0, 1); clear = 0). It is re-fitted on NEW-weather frames from scenes disjoint from every evaluation seed. The config-derived horizon is PRIVILEGED information and is used only (a) to define the regression target and (b) as an optional oracle reference arm, never described as camera-derived.
3. **Arms:** A (non-adaptive, unmodified) vs V (same network as historical Model B/C, input `c_vis_hat` from the image). Oracle-visibility arm only if time remains and only on a subset; historical naming: historical Model C == renamed Model B in the paper's terminology, kept traceable; the new arm id is `V` to prevent confusion with the 240 historical episodes.
4. **Evaluation protocol (fixed before any evaluation episode):** new weather implementation for both arms, density 0.05, horizon 1600 (same as historical, so stall behaviour remains visible), same scenario seeds and per-step noise seeds, held-out seeds (not used for the estimator fit or any tuning), conditions clear / fog {0.5, 1.0} / rain {0.5, 1.0} if budget permits, otherwise clear / fog 1.0 / rain 1.0. Energy: `bev_rl/energy.py` unchanged (simulator mass), never mixed with the PPO 1800 kg proxy.
5. **PPO direction:** audited; its 2,048-step checkpoint is described as preliminary exploration. Any PPO numbers in the paper come from the teammate's files and are reported in a separate table.
6. **Historical results** (240 episodes, OLD weather) stay untouched, are referenced as a separate historical experiment, and are never pooled with the new-weather results.

## Honest consequences for the paper
- The central adaptive result will rest on a smaller paired sample (10 seeds) than the historical 40; intervals are wide; no non-inferiority claim.
- There will be no newly trained adaptive checkpoint; the paper must say the adaptive network was trained under the previous weather implementation and re-validated (not retrained) under the new one.

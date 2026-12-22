# Extra experiments (fixed caution, IDM, oracle caution)

Seeds 32000-32049, traffic density 0.05, limit 1600 steps, same environment and energy model as the paper.
Outputs: `bev_policy/outputs/{fixedc05,idm_capped,idm_nocap,oracle}_<condition>/` (`episodes_raw.csv`, same columns as
the DAgger confirmatory CSV; `records/*.json`). `bev_policy/outputs/` is git-ignored: add with `git add -f`.

## Harness
The DAgger rows come from `final/estimator_refit_new_weather_2026-11-27/run_eval_modelB_refit4_estimator.py`.
`run_modelB_caution.py` runs that script unchanged except for the caution value passed to the network.
The oracle option of `run_task_b.ps1` was **not** used: it drives `bev_policy/dagger_ppo.py`, a different harness
(other weather noise stream and environment code), so its episodes would not pair with the DAgger rows.
The same applies to the existing `ppo_v4_rs001_*` results: PPO vs DAgger is a cross-harness comparison.

`mean_c_hat` in the fixed and oracle CSVs is the estimator's (shadow) value, not the value given to the policy.

## IDM baseline (`idm_baseline.py`)
**Privileged:** lead-vehicle gap/speed and route lane geometry come from simulator ground truth.
IDM: T = 1.5 s, s0 = 2 m, a_max = 1.5, b = 2.0, delta = 4, v0 = 30(1-c/3)/3.6 m/s.
Lateral: pure pursuit, lookahead max(5 m, 0.8 s x v), steering gain 1.0. Speed loop: pedal = 0.6 (v_ref - v) + 0.25 a.
Gains were set once and checked on seeds 31000-31002 (3/3 success, no cap); not tuned further.
The no-cap controller does not see the weather, so one run per seed is copied to all seven conditions.

## Reproduction check (clear, seed 32000, DAgger, this machine vs existing row)
| | steps | route completion | Wh/km |
|---|---|---|---|
| existing | 446 | 0.98794 | 88.17 |
| rerun | 446 | 0.98735 | 90.14 |

Same outcome and step count, not bit-identical (different machine). New runs on this machine are therefore
compared with DAgger rows recorded elsewhere; small energy differences (about 2 % in this one episode) can be
machine drift.

## Status and run order
Done on the first machine: IDM no cap, IDM capped, oracle caution rain 0.3 (50/50 each; IDM 350 episodes each).
**Fixed c = 0.5 (350 episodes) is split:** seeds 32000-32009 here (`run_fixedc05_part.ps1`), seeds 32010-32049 on a second machine (`HANDOFF_fixedc05.md`); merge with `merge_fixedc05.py`.
`results_summary.*` currently has no fixed-caution rows; rerun `task_c_compare.py` after those results are added.
`run_extra_queue.ps1` is the queue used here (IDM, oracle, then fixed c).

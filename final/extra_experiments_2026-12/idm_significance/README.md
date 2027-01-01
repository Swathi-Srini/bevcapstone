# IDM capped vs DAgger and DAgger + PPO: paired exact McNemar

Seeds 32000-32049, traffic density 0.05, paired on seed within each condition. Holm correction across the 7
conditions, separately for each comparison. The pooled row is descriptive only: the same 50 seeds repeat in every
condition, so pooled pairs are not independent.

Reproduce (from the repository root): `venv/Scripts/python.exe final/extra_experiments_2026-12/idm_significance/idm_vs_policy_mcnemar.py`
Output: `idm_vs_policy_mcnemar.csv`. Inputs are the raw per-episode CSVs read through `paper_data.load_all()`
(DAgger = `final/modelB_refit4_confirmatory_50seeds_2026-11-27`, PPO = `bev_policy/outputs/ppo_v4_rs001_*`, IDM capped = `bev_policy/outputs/idm_capped_*`).

"IDM-only" / "policy-only" = seeds where only that system succeeded.

| Condition | IDM vs DAgger (IDM-only : DAgger-only) | Holm p | IDM vs DAgger + PPO (IDM-only : PPO-only) | Holm p |
|---|---|---|---|---|
| clear | 16 : 0 | 0.0002 | 4 : 0 | 0.875 |
| fog 0.3 | 8 : 0 | 0.039 | 4 : 0 | 0.875 |
| fog 0.6 | 0 : 0 | 1.0 | 0 : 0 | 1.0 |
| fog 1.0 | 1 : 0 | 1.0 | 1 : 1 | 1.0 |
| rain 0.3 | 9 : 0 | 0.023 | 2 : 0 | 1.0 |
| rain 0.6 | 0 : 0 | 1.0 | 0 : 0 | 1.0 |
| rain 1.0 | 1 : 0 | 1.0 | 1 : 1 | 1.0 |
| pooled (descriptive) | 35 : 0 | - | 12 : 2 (p = 0.013) | - |

Reading: DAgger + PPO shows no detectable difference from IDM capped in any condition; DAgger alone is
significantly worse in clear, fog 0.3 and rain 0.3. With 50 seeds per condition the test has low power, so a
non-significant result is "no detectable difference", not equivalence. Pooled, IDM capped still leads (335 vs 325
successes of 350). IDM capped uses simulator state and the true weather level; the policy uses camera images only.

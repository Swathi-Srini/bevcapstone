"""Recompute the paper's numbers from the raw per-episode CSVs only.

    venv/Scripts/python.exe final/extra_experiments_2026-12/audit_paper_numbers.py

Writes audit_numbers.csv and audit_numbers.md, and prints any difference from results_summary.csv
(the earlier comparison table), so inconsistencies can be found before the paper is checked.
"""
from pathlib import Path

import pandas as pd

from paper_data import ORDER, gained_lost, load_all, table

HERE = Path(__file__).resolve().parent
d = load_all()
t = table(d)
gl = pd.concat([gained_lost(d, "DAgger", m) for m in ["PPO (dagger_ppo.py)", "PPO (DAgger harness)"] if m in set(d.model)], ignore_index=True)
t.to_csv(HERE / "audit_numbers.csv", index=False)
gl.to_csv(HERE / "audit_gained_lost.csv", index=False)


def fmt(v, f):
    return "-" if pd.isna(v) else format(v, f)


def md(model):
    s = t[t.model == model]
    out = [f"### {model}", "", "| condition | n | success % [Wilson 95% CI] | coll / off-road / timeout | speed m/s | Wh/km (all episodes) | Wh/km (successful episodes) | hard brakes / ep |", "|---|---|---|---|---|---|---|---|"]
    for _, r in s.iterrows():
        out.append(f"| {r.condition} | {r.episodes} | {r.success_pct:.1f} [{r.wilson_lo:.1f}, {r.wilson_hi:.1f}] | {r.collision} / {r.off_road} / {r.timeout} | "
                   f"{r.mean_speed:.2f} | {r.wh_per_km_all:.1f} | {fmt(r.wh_per_km_success, '.1f')} | {fmt(r.hard_brake_events, '.2f')} |")
    return out + [""]


lines = ["# Audit of paper numbers (recomputed from raw CSVs)", "",
         "Seeds 32000-32049. Speed and Wh/km are means over ALL episodes (including crashes and time-outs). 'pooled' = all conditions the model has "
         "(IDM no cap is 50 runs copied to 7 conditions, so its pooled n is 7x inflated; Oracle has rain 0.3 only; Fixed c=0.5 may be partial).",
         "Sources: DAgger = final/modelB_refit4_confirmatory_50seeds_2026-11-27; PPO = bev_policy/outputs/ppo_v4_rs001_* (dagger_ppo.py harness); "
         "IDM/oracle/fixed caution/PPO-in-DAgger-harness = their folders under bev_policy/outputs.", ""]
for m in t.model.unique():
    lines += md(m)
lines += ["## DAgger vs PPO: seeds gained and lost (paired on seed)", "",
          "gained = PPO succeeded where DAgger did not; lost = DAgger succeeded where PPO did not.", "",
          "| PPO variant | condition | pairs | gained | lost |", "|---|---|---|---|---|"]
for _, r in gl.iterrows():
    lines.append(f"| {r.b} | {r.condition} | {r.pairs} | {r.seeds_gained_by_b} | {r.seeds_lost_by_b} |")

# consistency with the earlier comparison table
bad = []
rs = HERE / "results_summary.csv"
if rs.exists():
    old = pd.read_csv(rs)
    name = {"DAgger (estimated c)": "DAgger", "New PPO rs001 (other harness)": "PPO (dagger_ppo.py)", "IDM capped (privileged)": "IDM capped",
            "IDM no cap (privileged)": "IDM no cap", "Oracle c": "Oracle c", "Fixed c=0.5": "Fixed c=0.5"}
    old["model"] = old.model.map(name)
    m = old.dropna(subset=["model"]).merge(t, on=["model", "condition"], suffixes=("_old", "_new"))
    for _, r in m.iterrows():
        for a, b in [("success_pct_old", "success_pct_new"), ("mean_speed_old", "mean_speed_new"), ("wh_per_km_all_old", "wh_per_km_all_new"),
                     ("hard_brake_events_old", "hard_brake_events_new"), ("episodes_old", "episodes_new")]:
            x, y = r[a], r[b]
            if not (pd.isna(x) and pd.isna(y)) and not (abs(x - y) < 1e-6):
                bad.append(f"{r.model} {r.condition}: {a[:-4]} results_summary={x} audit={y}")
lines += ["", "## Consistency with results_summary.csv", "",
          "No differences." if not bad else f"{len(bad)} difference(s):"] + [f"- {b}" for b in bad]
(HERE / "audit_numbers.md").write_text("\n".join(lines), encoding="utf-8")
print(t[t.condition == "pooled"][["model", "episodes", "success_pct", "mean_speed", "wh_per_km_all", "hard_brake_events"]].to_string(index=False))
print("\nDAgger vs PPO gained/lost:\n" + gl.to_string(index=False))
print("\nconsistency:", "no differences" if not bad else bad[:10])

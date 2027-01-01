"""Paired exact McNemar: IDM capped vs DAgger and vs DAgger + PPO (rs001), seeds 32000-32049, per condition.

Run from the repository root:  venv/Scripts/python.exe final/extra_experiments_2026-12/idm_significance/idm_vs_policy_mcnemar.py\nReads only the raw per-episode CSVs through paper_data.load_all().
Holm correction is applied within each comparison across the 7 conditions.  Pooled row is descriptive only
(the same 50 seeds repeat in every condition, so pooled pairs are not independent).
"""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import pandas as pd
from scipy.stats import binomtest
from paper_data import ORDER, load_all

d = load_all()
IDM = "IDM capped"
rows = []
for other in ["DAgger", "PPO (dagger_ppo.py)"]:
    fam = []
    for cond in ORDER:
        a = d[(d.model == IDM) & (d.condition == cond)].set_index("seed").success
        b = d[(d.model == other) & (d.condition == cond)].set_index("seed").success
        s = a.index.intersection(b.index)
        idm_only = int(((a[s] == 1) & (b[s] == 0)).sum())
        oth_only = int(((a[s] == 0) & (b[s] == 1)).sum())
        nd = idm_only + oth_only
        p = binomtest(idm_only, nd, 0.5).pvalue if nd else 1.0
        fam.append(dict(comparison=f"{IDM} vs {other}", condition=cond, pairs=len(s), idm_success=int(a[s].sum()), other_success=int(b[s].sum()),
                        idm_only=idm_only, other_only=oth_only, p_exact=p))
    # Holm
    order = sorted(range(len(fam)), key=lambda i: fam[i]["p_exact"])
    m, prev = len(fam), 0.0
    for r, i in enumerate(order):
        prev = max(prev, min(1.0, (m - r) * fam[i]["p_exact"]))
        fam[i]["p_holm"] = prev
    tot = dict(comparison=f"{IDM} vs {other}", condition="pooled (descriptive)", pairs=sum(f["pairs"] for f in fam),
               idm_success=sum(f["idm_success"] for f in fam), other_success=sum(f["other_success"] for f in fam),
               idm_only=sum(f["idm_only"] for f in fam), other_only=sum(f["other_only"] for f in fam))
    nd = tot["idm_only"] + tot["other_only"]
    tot["p_exact"] = binomtest(tot["idm_only"], nd, 0.5).pvalue if nd else 1.0
    tot["p_holm"] = float("nan")
    rows += fam + [tot]
t = pd.DataFrame(rows)
t.to_csv(HERE / "idm_vs_policy_mcnemar.csv", index=False)
print(t.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


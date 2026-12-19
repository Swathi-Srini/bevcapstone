"""Task B comparison: estimated vs oracle vs noisy caution. Paired on seed. Writes task_b/compare/ only.
Run from E:/Capstone/bevcapstone:  python final/extra_experiments_2026-12/task_b_compare.py"""
import glob, os
import numpy as np, pandas as pd
from scipy import stats
OUT = "final/extra_experiments_2026-12/task_b/compare"; os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(20261219)
def cond(w, s): return "clear:0.0" if w.startswith("clear") else f"{w.split(':')[0]}:{float(s):.1f}"
def load(path, label_fn):
    d = pd.read_csv(path); d = d[d.seed.between(32000, 32049)]
    sev = d["severity"] if "severity" in d else d.weather.str.split(":").str[1].astype(float)
    return pd.DataFrame({"model": [label_fn(m) for m in d.model], "condition": [cond(w, s) for w, s in zip(d.weather.astype(str), sev)],
        "seed": d.seed, "outcome": d.outcome.replace({"collision": "crash"}), "route_completion": d.route_completion,
        "mean_speed": d.mean_speed, "wh_per_km": d.wh_per_km, "hard_braking_events": d.hard_brake_events, "mean_caution": d.mean_c_hat})
def label(m):
    p = "PPO" if m.startswith("PPO") else "DAgger"
    return p + ("_oracle" if "_oracle" in m else "_noisy" if "_noisy" in m else "_est")
frames = [load("final/modelB_refit4_confirmatory_50seeds_2026-11-27/episodes_raw.csv", lambda m: "DAgger_est"),
          load("bev_policy/outputs/ppo_v4_rs001_clear_fog03/episodes_raw.csv", lambda m: "PPO_est")]
for f in glob.glob("final/extra_experiments_2026-12/task_b/*/episodes_raw.csv"):
    frames.append(load(f, label))
t = pd.concat(frames).drop_duplicates(["model", "condition", "seed"])
t["success"] = (t.outcome == "success").astype(int)
t["true_sev"] = t.condition.map(lambda c: float(c.split(":")[1]))
t["est_error"] = t.mean_caution - t.true_sev
t.to_csv(f"{OUT}/tidy_taskb.csv", index=False)
def boot(d, B=10000):
    idx = rng.integers(0, len(d), (B, len(d))); m = d[idx].mean(1)
    return d.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)
pairs = [("DAgger_oracle", "DAgger_est"), ("PPO_oracle", "PPO_est"), ("PPO_noisy", "PPO_est"), ("PPO_noisy", "PPO_oracle")]
rows = []
for a, b in pairs:
    for c in sorted(set(t[t.model == a].condition) & set(t[t.model == b].condition)):
        A = t[(t.model == a) & (t.condition == c)].set_index("seed"); B = t[(t.model == b) & (t.condition == c)].set_index("seed")
        sh = A.index.intersection(B.index)
        if len(sh) < 5: continue
        A, B = A.loc[sh], B.loc[sh]
        n10 = int(((A.success == 1) & (B.success == 0)).sum()); n01 = int(((A.success == 0) & (B.success == 1)).sum())
        r = dict(condition=c, model_a=a, model_b=b, n_paired=len(sh), success_a=A.success.mean(), success_b=B.success.mean(),
                 a_only=n10, b_only=n01, mcnemar_exact_p=stats.binomtest(n10, n10 + n01, .5).pvalue if n10 + n01 else 1.0,
                 est_error_b=B.est_error.mean())
        for name, col, both in [("route_completion", "route_completion", 0), ("mean_speed", "mean_speed", 0),
                                ("wh_per_km_ALL", "wh_per_km", 0), ("wh_per_km_SUCCESS_BOTH", "wh_per_km", 1)]:
            ok = ~(A[col].isna() | B[col].isna()).to_numpy()
            if both: ok &= ((A.success == 1) & (B.success == 1)).to_numpy()
            if ok.sum() >= 5:
                m, lo, hi = boot((A[col] - B[col]).to_numpy(float)[ok]); r.update({f"{name}_diff": m, f"{name}_lo": lo, f"{name}_hi": hi, f"{name}_n": int(ok.sum())})
        rows.append(r)
pd.DataFrame(rows).to_csv(f"{OUT}/taskb_pairwise.csv", index=False)
cov = t.groupby(["model", "condition"]).size().unstack(fill_value=0); cov.to_csv(f"{OUT}/taskb_coverage.csv")
print(cov.to_string()); print(pd.DataFrame(rows).round(3).to_string() if rows else "no paired Task B data yet")

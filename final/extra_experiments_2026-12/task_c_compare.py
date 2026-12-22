"""Compare DAgger (estimated c) with PPO, fixed c = 0.5, IDM and oracle caution.  Analysis only.

    venv/Scripts/python.exe final/extra_experiments_2026-12/task_c_compare.py

Writes results_summary.csv and results_summary.md next to this file.  Works on partial results.
Success is not a safety measure; no safety claim is made.
"""
import glob
from pathlib import Path

import pandas as pd
from scipy import stats

from common_extra import CONDS, ROOT, OUTPUTS, MAIN_CSV, SEEDS

HERE = Path(__file__).resolve().parent
ORDER = [f"{k}:{l}" for k, l in CONDS]


def load(paths, model=None):
    frames = []
    for p in paths:
        d = pd.read_csv(p, encoding="utf-8-sig")
        w = d["weather"].astype(str)
        sev = d["severity"] if "severity" in d else w.str.split(":").str[1].astype(float)
        d["condition"] = [f"{a.split(':')[0]}:{float(b):.1f}" for a, b in zip(w, sev)]
        if model:
            d["model"] = model
        frames.append(d[["model", "condition", "seed", "outcome", "mean_speed", "wh_per_km", "hard_brake_events"]])
    if not frames:
        return None
    d = pd.concat(frames, ignore_index=True)
    d["outcome"] = d.outcome.replace({"collision": "crash"})
    return d[d.seed.isin(SEEDS)].drop_duplicates(["model", "condition", "seed"])


def wilson(k, n, z=1.959964):
    p, den = k / n, 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / den
    return mid - half, mid + half


def mcnemar(base, other):
    """Exact McNemar on the shared (condition, seed) pairs -> (n pairs, DAgger-only, other-only, p)."""
    m = base.merge(other, on=["condition", "seed"], suffixes=("_a", "_b"))
    a, b = m.outcome_a == "success", m.outcome_b == "success"
    x, y = int((a & ~b).sum()), int((~a & b).sum())
    p = stats.binomtest(x, x + y).pvalue if x + y else 1.0
    return len(m), x, y, p if len(m) else float("nan")


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, running = [None] * len(ps), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = running
    return adj


dagger = load([MAIN_CSV], "DAgger")
models = {"DAgger (estimated c)": dagger}
sources = {
    "New PPO rs001 (other harness)": glob.glob(str(OUTPUTS / "ppo_v4_rs001_*" / "episodes_raw.csv")),
    "Fixed c=0.5": glob.glob(str(OUTPUTS / "fixedc05_*" / "episodes_raw.csv")),
    "IDM capped (privileged)": glob.glob(str(OUTPUTS / "idm_capped_*" / "episodes_raw.csv")),
    "IDM no cap (privileged)": glob.glob(str(OUTPUTS / "idm_nocap_*" / "episodes_raw.csv")),
    "Oracle c": glob.glob(str(OUTPUTS / "oracle_*" / "episodes_raw.csv")),
    "PPO in DAgger harness": glob.glob(str(OUTPUTS / "ppo_in_daggerharness_*" / "episodes_raw.csv")),
}
# earlier oracle / noisy runs from run_task_b.ps1 (dagger_ppo harness), one group per run type
for p in glob.glob(str(HERE / "task_b" / "*" / "episodes_raw.csv")):
    policy, source = Path(p).parent.name.split("_")[:2]
    sources.setdefault(f"Old {policy} {source} (other harness)", []).append(p)
for name, paths in sources.items():
    d = load(paths, name)
    if d is not None:
        models[name] = d

rows = []
for name, d in models.items():
    block = []
    for cond in ORDER + ["pooled"]:
        g = d if cond == "pooled" else d[d.condition == cond]
        if g.empty:
            continue
        n, k = len(g), int((g.outcome == "success").sum())
        lo, hi = wilson(k, n)
        ok = g[g.outcome == "success"]
        r = dict(model=name, condition=cond, episodes=n, success_pct=100 * k / n, wilson_lo=100 * lo, wilson_hi=100 * hi,
                 collision=int((g.outcome == "crash").sum()), off_road=int((g.outcome == "off_road").sum()),
                 timeout=int((g.outcome == "timeout").sum()), mean_speed=g.mean_speed.mean(), wh_per_km_all=g.wh_per_km.mean(),
                 wh_per_km_success=ok.wh_per_km.mean(), hard_brake_events=g.hard_brake_events.mean(),
                 incomplete=cond != "pooled" and n < 40)
        if name != "DAgger (estimated c)":
            base = dagger if cond == "pooled" else dagger[dagger.condition == cond]
            r["pairs"], r["dagger_only"], r["model_only"], r["mcnemar_p"] = mcnemar(base, g)
        block.append(r)
    per = [r for r in block if r["condition"] != "pooled" and "mcnemar_p" in r]
    # Holm over the 7 conditions; conditions not yet run count as p = 1
    for r, p in zip(per, holm([r["mcnemar_p"] for r in per] + [1.0] * (7 - len(per)))):
        r["mcnemar_p_holm"] = p
    rows += block

res = pd.DataFrame(rows)
res.to_csv(HERE / "results_summary.csv", index=False)


def num(v, fmt):
    return "" if pd.isna(v) else format(v, fmt)


def table(names):
    out = ["| model | condition | n | success % [95% CI] | coll / off / timeout | speed m/s | Wh/km all | Wh/km success | hard brakes | McNemar p (Holm) |",
           "|" + "---|" * 10]
    for _, r in res[res.model.isin(names)].iterrows():
        p = num(r.get("mcnemar_p_holm"), ".3f") or (num(r.get("mcnemar_p"), ".3f") + " (unadj.)" if not pd.isna(r.get("mcnemar_p", float("nan"))) else "")
        flag = " **(<40)**" if r.incomplete else ""
        out.append(f"| {r.model} | {r.condition} | {r.episodes}{flag} | {r.success_pct:.1f} [{r.wilson_lo:.1f}, {r.wilson_hi:.1f}] | "
                   f"{r.collision} / {r.off_road} / {r.timeout} | {r.mean_speed:.2f} | {r.wh_per_km_all:.1f} | {num(r.wh_per_km_success, '.1f')} | "
                   f"{r.hard_brake_events:.2f} | {p} |")
    return out


ref = "DAgger (estimated c)"
lines = ["# Extra experiments: results", "",
         "Seeds 32000-32049, paired with DAgger on (condition, seed). McNemar is exact; Holm adjustment is over the 7 conditions.",
         "The pooled p is unadjusted and treats seeds repeated across conditions as independent: read it as descriptive.",
         "New runs were made on a different machine from the DAgger rows (see README). Success is not a safety claim.", ""]
for title, names in [("Experiment 1: fixed caution", ["Fixed c=0.5"]),
                     ("Experiment 2: IDM baseline", ["IDM capped (privileged)", "IDM no cap (privileged)"]),
                     ("Experiment 3: oracle caution", ["Oracle c"] + [m for m in models if m.startswith("Old ")]),
                     ("Experiment 4: PPO inside the DAgger evaluator (clear, rain 0.3)", ["PPO in DAgger harness"]),
                     ("Reference: new PPO", ["New PPO rs001 (other harness)"])]:
    lines += [f"## {title}", ""] + table([ref] + names if title.startswith("Experiment") else [ref] + names) + [""]
(HERE / "results_summary.md").write_text("\n".join(lines), encoding="utf-8")

short = res[res.condition == "pooled"][["model", "episodes", "success_pct", "mean_speed"]]
print(short.to_string(index=False))


# ---- PPO inside the DAgger evaluator: like-for-like vs DAgger, and vs the earlier PPO run (other script) ----
H, OLD = "PPO in DAgger harness", "New PPO rs001 (other harness)"
if H in models:
    h, old = models[H], models[OLD]
    conds_h = [c for c in ORDER if c in set(h.condition)]
    rows2 = []
    for cond in conds_h + ["pooled"]:
        sel = (lambda d: d) if cond == "pooled" else (lambda d, c=cond: d[d.condition == c])
        hh = sel(h)
        for other_name, full in (("DAgger", dagger), ("PPO other harness", old)):
            other = sel(full[full.condition.isin(conds_h)])
            other = other[other.seed.isin(hh.seed)] if cond != "pooled" else other.merge(hh[["condition", "seed"]], on=["condition", "seed"])
            n, x, y, p = mcnemar(other, hh)            # x = other-only successes, y = PPO-in-harness-only successes
            both = hh.merge(other, on=["condition", "seed"], suffixes=("_h", "_o"))
            rows2.append(dict(condition=cond, vs=other_name, pairs=n, vs_only_success=x, ppo_harness_only_success=y, mcnemar_p=p,
                              ppo_harness_success_pct=100 * (both.outcome_h == "success").mean(), vs_success_pct=100 * (both.outcome_o == "success").mean(),
                              speed_diff=(both.mean_speed_h - both.mean_speed_o).mean(), wh_per_km_diff=(both.wh_per_km_h - both.wh_per_km_o).mean(),
                              hard_brakes_diff=(both.hard_brake_events_h - both.hard_brake_events_o).mean()))
    r2 = pd.DataFrame(rows2)
    r2.to_csv(HERE / "results_ppo_in_dagger_harness.csv", index=False)
    md2 = ["", "## PPO inside the DAgger evaluator: paired comparisons", "",
           "Same seeds; 'diff' = PPO-in-DAgger-harness minus the other model, means over all episodes of the shared seeds. McNemar exact, unadjusted (2 conditions).",
           "Caveat: the PPO was trained in the other script's environment, so it runs slightly outside its training conditions here.", "",
           "| condition | vs | pairs | other-only / PPO-harness-only successes | McNemar p | success % (PPO harness vs other) | speed diff | Wh/km diff | hard brakes diff |", "|---|---|---|---|---|---|---|---|---|"]
    for _, r in r2.iterrows():
        md2.append(f"| {r.condition} | {r.vs} | {r.pairs} | {r.vs_only_success} / {r.ppo_harness_only_success} | {r.mcnemar_p:.3f} | "
                   f"{r.ppo_harness_success_pct:.1f} vs {r.vs_success_pct:.1f} | {r.speed_diff:+.2f} | {r.wh_per_km_diff:+.1f} | {r.hard_brakes_diff:+.2f} |")
    with open(HERE / "results_summary.md", "a", encoding="utf-8") as fh:
        fh.write("\n".join(md2) + "\n")
    print("\n" + r2[["condition", "vs", "pairs", "ppo_harness_success_pct", "vs_success_pct", "mcnemar_p"]].to_string(index=False))

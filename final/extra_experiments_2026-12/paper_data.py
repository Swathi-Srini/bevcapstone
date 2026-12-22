"""Load every per-episode result file the paper tables use, straight from the raw CSVs, into one tidy table.

Used by audit_paper_numbers.py and make_paper_tables.py.  Nothing here reads results_summary.* or any typed number.
"""
import glob

import pandas as pd

from common_extra import CONDS, MAIN_CSV, OUTPUTS, ROOT, SEEDS

ORDER = [f"{k}:{l:.1f}" for k, l in CONDS]
HOME = OUTPUTS


def _std(path, model):
    """Evaluator-schema CSVs (DAgger, new PPO, IDM, oracle, fixed caution)."""
    d = pd.read_csv(path, encoding="utf-8-sig")
    w = d["weather"].astype(str)
    sev = d["severity"] if "severity" in d else w.str.split(":").str[1].astype(float)
    return pd.DataFrame({
        "model": model, "condition": [f"{a.split(':')[0]}:{float(b):.1f}" for a, b in zip(w, sev)], "seed": d["seed"],
        "outcome": d["outcome"].replace({"collision": "crash"}), "mean_speed": d["mean_speed"], "wh_per_km": d["wh_per_km"],
        "hard_brake_events": d["hard_brake_events"], "source": str(path).replace("\\", "/")})


def _bc(path, model):
    """BC CSVs (old schema: no hard-brake column)."""
    d = pd.read_csv(path)
    return pd.DataFrame({
        "model": model, "condition": [f"{w}:{float(l):.1f}" if w != "clear" else "clear:0.0" for w, l in zip(d.weather, d.weather_level)],
        "seed": d["seed"], "outcome": d["outcome"].replace({"collision": "crash"}), "mean_speed": d["mean_speed_mps"],
        "wh_per_km": d["estimated_wh_per_km"], "hard_brake_events": float("nan"), "source": str(path).replace("\\", "/")})


def load_all():
    frames = [_std(MAIN_CSV, "DAgger")]
    groups = [("PPO (dagger_ppo.py)", "ppo_v4_rs001_*"), ("IDM capped", "idm_capped_*"), ("IDM no cap", "idm_nocap_*"),
              ("Oracle c", "oracle_*"), ("Fixed c=0.5", "fixedc05_*"), ("PPO (DAgger harness)", "ppo_in_daggerharness_*")]
    for model, pat in groups:
        for p in sorted(glob.glob(str(OUTPUTS / pat / "episodes_raw.csv"))):
            frames.append(_std(p, model))
    for p in sorted(glob.glob(str(OUTPUTS / "bc_clear_fixedcam_50seed" / "*" / "*.csv"))):
        frames.append(_bc(p, "BC (clear, fixed cam)"))
    # BC sparse: the refit model (bc_sparse_fixedcam_5eps.pt, camera-pose fix), 10-seed chunks per condition.  This is Table I's BC sparse row.
    for p in sorted(glob.glob(str(OUTPUTS / "bc_sparse_fixedcam_50seed" / "*" / "*.csv"))):
        frames.append(_bc(p, "BC (sparse traffic)"))
    # Old pre-fix BC sparse model: kept on disk, listed only so the audit can show it is not the paper's row.
    for p in glob.glob(str(OUTPUTS / "sparse_BC_005train_50seed" / "all_350_episode_results.csv")):
        frames.append(_bc(p, "BC sparse (pre-fix, not used)"))
    d = pd.concat(frames, ignore_index=True)
    d = d[d.seed.isin(SEEDS)].drop_duplicates(["model", "condition", "seed"])
    d["success"] = (d.outcome == "success").astype(int)
    return d


def wilson(k, n, z=1.959964):
    if n == 0:
        return float("nan"), float("nan")
    p, den = k / n, 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / den
    return 100 * (mid - half), 100 * (mid + half)


def summarize(g):
    n, k = len(g), int(g.success.sum())
    lo, hi = wilson(k, n)
    return dict(episodes=n, successes=k, success_pct=100 * k / n if n else float("nan"), wilson_lo=lo, wilson_hi=hi,
                collision=int((g.outcome == "crash").sum()), off_road=int((g.outcome == "off_road").sum()),
                timeout=int((g.outcome == "timeout").sum()), mean_speed=g.mean_speed.mean(), wh_per_km_all=g.wh_per_km.mean(),
                wh_per_km_success=g.loc[g.success == 1, "wh_per_km"].mean(),
                hard_brake_events=g.hard_brake_events.mean())


def table(d):
    """One row per (model, condition) plus 'pooled' = all conditions the model has."""
    rows = []
    for model, m in d.groupby("model", sort=False):
        for cond in [c for c in ORDER if c in set(m.condition)] + ["pooled"]:
            g = m if cond == "pooled" else m[m.condition == cond]
            rows.append(dict(model=model, condition=cond, **summarize(g)))
    return pd.DataFrame(rows)


def gained_lost(d, a="DAgger", b="PPO (dagger_ppo.py)"):
    """Seeds where b succeeded and a did not (gained) and vice versa (lost), per condition and pooled."""
    rows, tot = [], [0, 0, 0]
    for cond in ORDER:
        x = d[(d.model == a) & (d.condition == cond)].set_index("seed").success
        y = d[(d.model == b) & (d.condition == cond)].set_index("seed").success
        s = x.index.intersection(y.index)
        if len(s) == 0:
            continue
        gained, lost = int(((x[s] == 0) & (y[s] == 1)).sum()), int(((x[s] == 1) & (y[s] == 0)).sum())
        rows.append(dict(condition=cond, a=a, b=b, pairs=len(s), seeds_gained_by_b=gained, seeds_lost_by_b=lost))
        tot = [tot[0] + len(s), tot[1] + gained, tot[2] + lost]
    if rows:
        rows.append(dict(condition="pooled", a=a, b=b, pairs=tot[0], seeds_gained_by_b=tot[1], seeds_lost_by_b=tot[2]))
    return pd.DataFrame(rows)

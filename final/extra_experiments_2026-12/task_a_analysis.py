"""Task A: analysis only (no simulator). Reads existing per-episode results, writes only to task_a/.

Run from E:/Capstone/bevcapstone:  python final/extra_experiments_2026-12/task_a_analysis.py
"""
import glob, itertools, json, os
import numpy as np, pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = "."
OUT = "final/extra_experiments_2026-12/task_a"
os.makedirs(OUT, exist_ok=True)
SEEDS = range(32000, 32050)
COND_ORDER = ["clear:0.0", "fog:0.3", "fog:0.6", "fog:1.0", "rain:0.3", "rain:0.6", "rain:1.0"]
rng = np.random.default_rng(20261219)

# ---------------------------------------------------------------- 1. load
def norm_outcome(o):
    o = str(o)
    return {"collision": "crash", "crash": "crash", "success": "success",
            "off_road": "off_road", "timeout": "timeout"}.get(o, o)

def cond(w, s):
    return "clear:0.0" if w.startswith("clear") else f"{w.split(':')[0]}:{float(s):.1f}"

frames, inventory = [], []

def add_raw(path, label, keep=None):
    d = pd.read_csv(path)
    if "severity" in d:
        sev = d["severity"]
    else:
        sev = d["weather"].str.split(":").str[1].astype(float)
    d["condition"] = [cond(w, s) for w, s in zip(d["weather"].astype(str), sev)]
    d = d[d.seed.isin(SEEDS)]
    if keep is not None:
        d = d[d.model.isin(keep)]
    t = pd.DataFrame({
        "model": label, "condition": d["condition"], "seed": d["seed"],
        "outcome": d["outcome"].map(norm_outcome), "route_completion": d["route_completion"],
        "mean_speed": d["mean_speed"], "wh_per_km": d["wh_per_km"],
        "hard_braking_events": d["hard_brake_events"], "mean_caution": d["mean_c_hat"],
        "source_file": path.replace("\\", "/")})
    frames.append(t)

add_raw("final/modelB_refit4_confirmatory_50seeds_2026-11-27/episodes_raw.csv", "DAgger")
for run in ["clear_fog03", "fog06", "fog10", "rain_0.3", "rain_0.6", "rain_1.0"]:
    add_raw(f"bev_policy/outputs/ppo_v4_rs001_{run}/episodes_raw.csv", "PPO_final_rs001")
add_raw("bev_policy/outputs/ppo_from_modelB_dagger_v1_v4_fog_rain_50seed/episodes_raw.csv", "PPO_v1_v4")
add_raw("bev_policy/outputs/ppo_from_modelB_dagger_v4_retrained_50seed_fog06_fog10/episodes_raw.csv", "PPO_v4_retrained")

# legacy per-condition CSVs: no route completion / hard braking / caution columns
for model, label in [("BC", "BC_legacy"), ("PPO_5000", "PPO5000_legacy")]:
    for f in sorted(glob.glob(f"bev_policy/outputs/final_paired_50seed_005/{model}/*/*.csv")):
        d = pd.read_csv(f)
        d = d[d.seed.isin(SEEDS)]
        frames.append(pd.DataFrame({
            "model": label, "condition": [cond(w, l) for w, l in zip(d.weather, d.weather_level)],
            "seed": d.seed, "outcome": d.outcome.map(norm_outcome), "route_completion": np.nan,
            "mean_speed": d.mean_speed_mps, "wh_per_km": d.estimated_wh_per_km,
            "hard_braking_events": np.nan, "mean_caution": np.nan,
            "source_file": f.replace("\\", "/")}))

tidy = pd.concat(frames, ignore_index=True)
tidy["true_severity"] = tidy.condition.map(lambda c: float(c.split(":")[1]))
tidy["success"] = (tidy.outcome == "success").astype(int)
tidy = tidy.drop_duplicates(["model", "condition", "seed"])
tidy.to_csv(f"{OUT}/tidy_episodes.csv", index=False)

inv = (tidy.groupby(["model", "condition"]).agg(episodes=("seed", "size"),
       seed_min=("seed", "min"), seed_max=("seed", "max"), source_file=("source_file", "first"))
       .reset_index())
inv.to_csv(f"{OUT}/inventory_models_conditions.csv", index=False)
print(inv.pivot(index="model", columns="condition", values="episodes").reindex(columns=COND_ORDER).to_string())

# ---------------------------------------------------------------- 2. pairwise stats
def boot_ci(diff, B=10000):
    n = len(diff)
    idx = rng.integers(0, n, size=(B, n))
    means = diff[idx].mean(axis=1)
    return diff.mean(), np.percentile(means, 2.5), np.percentile(means, 97.5)

rows = []
MIN_N = 10
for c in COND_ORDER:
    sub = tidy[tidy.condition == c]
    models = sorted(sub.model.unique())
    for a, b in itertools.combinations(models, 2):
        A = sub[sub.model == a].set_index("seed"); Bm = sub[sub.model == b].set_index("seed")
        shared = A.index.intersection(Bm.index)
        if len(shared) < MIN_N:
            continue
        A, Bm = A.loc[shared], Bm.loc[shared]
        n10 = int(((A.success == 1) & (Bm.success == 0)).sum())
        n01 = int(((A.success == 0) & (Bm.success == 1)).sum())
        p = stats.binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0
        row = dict(condition=c, model_a=a, model_b=b, n_paired=len(shared),
                   success_a=A.success.mean(), success_b=Bm.success.mean(),
                   success_diff_a_minus_b=A.success.mean() - Bm.success.mean(),
                   a_only_success=n10, b_only_success=n01, mcnemar_exact_p=p)
        for name, col, mask_succ in [("route_completion", "route_completion", False),
                                     ("mean_speed", "mean_speed", False),
                                     ("wh_per_km_ALL_episodes", "wh_per_km", False),
                                     ("wh_per_km_SUCCESS_ONLY", "wh_per_km", True)]:
            x, y = A[col].to_numpy(float), Bm[col].to_numpy(float)
            ok = ~(np.isnan(x) | np.isnan(y))
            if mask_succ:  # seeds where BOTH models succeeded
                ok &= (A.success.to_numpy() == 1) & (Bm.success.to_numpy() == 1)
            if ok.sum() < MIN_N:
                row.update({f"{name}_diff": np.nan, f"{name}_lo": np.nan, f"{name}_hi": np.nan, f"{name}_n": int(ok.sum())})
                continue
            m, lo, hi = boot_ci((x - y)[ok])
            row.update({f"{name}_diff": m, f"{name}_lo": lo, f"{name}_hi": hi, f"{name}_n": int(ok.sum())})
        rows.append(row)
pw = pd.DataFrame(rows)
pw.to_csv(f"{OUT}/pairwise_stats.csv", index=False)

# per model x condition descriptive table (all vs success-only energy)
desc = tidy.groupby(["model", "condition"]).apply(lambda g: pd.Series({
    "n": len(g), "success_rate": g.success.mean(), "crash": (g.outcome == "crash").sum(),
    "off_road": (g.outcome == "off_road").sum(), "timeout": (g.outcome == "timeout").sum(),
    "route_completion": g.route_completion.mean(), "mean_speed_all": g.mean_speed.mean(),
    "mean_speed_success": g[g.success == 1].mean_speed.mean(),
    "wh_per_km_all": g.wh_per_km.mean(), "wh_per_km_success": g[g.success == 1].wh_per_km.mean(),
    "hard_braking": g.hard_braking_events.mean(), "mean_caution": g.mean_caution.mean()})).reset_index()
desc.to_csv(f"{OUT}/descriptive_by_model_condition.csv", index=False)

# ---------------------------------------------------------------- 3. scatter
plt.rcParams.update({"font.size": 7, "axes.labelsize": 7, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.6})
plot_models = ["DAgger", "PPO_final_rs001", "PPO_v1_v4", "BC_legacy", "PPO5000_legacy"]
colors = dict(zip(plot_models, ["#0072B2", "#D55E00", "#E69F00", "#009E73", "#CC79A7"]))
marker = {"clear": "o", "fog": "s", "rain": "^"}
fig, ax = plt.subplots(figsize=(3.3, 2.7), dpi=300)
fits = []
for m in plot_models:
    g = tidy[(tidy.model == m) & (tidy.success == 1)].dropna(subset=["mean_speed", "wh_per_km"])  # successful episodes only
    if len(g) < 10:
        continue
    for wt, mk in marker.items():
        h = g[g.condition.str.startswith(wt)]
        ax.scatter(h.mean_speed, h.wh_per_km, s=3, c=colors[m], marker=mk, alpha=0.35, linewidths=0)
    sl, ic, r, pv, _ = stats.linregress(g.mean_speed, g.wh_per_km)
    xs = np.linspace(g.mean_speed.min(), g.mean_speed.max(), 20)
    ax.plot(xs, ic + sl * xs, c=colors[m], lw=1.0, label=m.replace("_", " "))
    fits.append(dict(model=m, n=len(g), slope_wh_per_km_per_mps=sl, intercept=ic, r=r, p=pv))
ax.set_xlabel("Mean speed (m/s)"); ax.set_ylabel("Energy (Wh/km)")
ax.set_ylim(40, 200)
h1 = ax.legend(loc="upper right", frameon=False, handlelength=1.2)
from matplotlib.lines import Line2D
ax.add_artist(h1)
ax.legend(handles=[Line2D([], [], marker=v, ls="", c="k", ms=3, label=k) for k, v in marker.items()],
          loc="upper left", frameon=False, handletextpad=0.1, borderpad=0.2)
fig.tight_layout(pad=0.4)
fig.savefig(f"{OUT}/wh_vs_speed.pdf"); fig.savefig(f"{OUT}/wh_vs_speed.png")
pd.DataFrame(fits).to_csv(f"{OUT}/wh_vs_speed_fits.csv", index=False)

# ---------------------------------------------------------------- 4. failure analysis
crash = tidy[tidy.outcome == "crash"]
cs = (crash.groupby(["model", "condition"]).seed.apply(lambda s: " ".join(map(str, sorted(s)))).reset_index()
      .rename(columns={"seed": "crashed_seeds"}))
cs["n_crashed"] = cs.crashed_seeds.str.split().str.len()
cs.to_csv(f"{OUT}/crashed_seeds.csv", index=False)

ov = []
for c in COND_ORDER:
    sets = {m: set(crash[(crash.model == m) & (crash.condition == c)].seed)
            for m in tidy[tidy.condition == c].model.unique()
            if (tidy[(tidy.model == m) & (tidy.condition == c)].seed.nunique() >= 40)}
    for a, b in itertools.combinations(sorted(sets), 2):
        u = sets[a] | sets[b]
        ov.append(dict(condition=c, model_a=a, model_b=b, crashed_a=len(sets[a]), crashed_b=len(sets[b]),
                       both=len(sets[a] & sets[b]), either=len(u),
                       jaccard=len(sets[a] & sets[b]) / len(u) if u else np.nan,
                       shared_seeds=" ".join(map(str, sorted(sets[a] & sets[b])))))
pd.DataFrame(ov).to_csv(f"{OUT}/crash_overlap_pairs.csv", index=False)

# crashed by all full-coverage models within a condition
allc = []
for c in COND_ORDER:
    ms = [m for m in tidy[tidy.condition == c].model.unique()
          if tidy[(tidy.model == m) & (tidy.condition == c)].seed.nunique() >= 40]
    if len(ms) >= 2:
        s = set.intersection(*[set(crash[(crash.model == m) & (crash.condition == c)].seed) for m in ms])
        allc.append(dict(condition=c, models=" ".join(ms), crashed_by_all=len(s), seeds=" ".join(map(str, sorted(s)))))
pd.DataFrame(allc).to_csv(f"{OUT}/crash_overlap_all_models.csv", index=False)

est = tidy.dropna(subset=["mean_caution"]).copy()
est["est_error"] = est.mean_caution - est.true_severity
est["group"] = np.where(est.success == 1, "successful", "failed")
ee = est.groupby(["model", "condition", "group"]).est_error.agg(["size", "mean", "std"]).reset_index()
ee.to_csv(f"{OUT}/estimator_error_failed_vs_success.csv", index=False)
tests = []
for (m, c), g in est.groupby(["model", "condition"]):
    f_, s_ = g[g.success == 0].est_error, g[g.success == 1].est_error
    if len(f_) >= 3 and len(s_) >= 3:
        tests.append(dict(model=m, condition=c, n_failed=len(f_), n_success=len(s_),
                          err_failed=f_.mean(), err_success=s_.mean(),
                          mannwhitney_p=stats.mannwhitneyu(f_, s_).pvalue))
pd.DataFrame(tests).to_csv(f"{OUT}/estimator_error_tests.csv", index=False)
pooled = est[est.model.isin(["DAgger", "PPO_final_rs001", "PPO_v1_v4"])].groupby(["condition", "group"]).est_error.mean().unstack()
pooled.to_csv(f"{OUT}/estimator_error_pooled_by_condition.csv")

def md(df, index=True):
    df = df.reset_index() if index else df
    cols = [str(c) for c in df.columns]
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in r.values) + " |")
    return "\n".join(out)

# ---------------------------------------------------------------- 5. summary.md
def fmt(r, k, d=2):
    return f"{r[k+'_diff']:+.{d}f} [{r[k+'_lo']:+.{d}f}, {r[k+'_hi']:+.{d}f}] (n={int(r[k+'_n'])})"
L = ["# Task A summary (existing data only, no simulator)", "",
     "Seeds 32000-32049; paired on seed; bootstrap = 10,000 paired resamples; McNemar = exact binomial.",
     "Model labels: DAgger = B_refit4 confirmatory run; PPO_final_rs001 = ppo_from_modelB_dagger_v4_rs001 (all seven conditions);",
     "PPO_v1_v4 = EARLIER checkpoint ppo_from_modelB_dagger_v1 with v4 estimator (no clear run; see coverage table);",
     "BC_legacy / PPO5000_legacy = older final_paired_50seed_005 runs (no route-completion, hard-braking or caution columns).",
     "`wh_per_km_ALL_episodes` = all shared seeds; `wh_per_km_SUCCESS_ONLY` = seeds where BOTH models succeeded.", "",
     "## Coverage (episodes on disk)", "",
     md(inv.pivot(index="model", columns="condition", values="episodes").reindex(columns=COND_ORDER).fillna(0).astype(int)), "",
     "## PPO_final_rs001 vs DAgger (all seven conditions)", ""]
for _, r in pw[(pw.model_a == "DAgger") & (pw.model_b == "PPO_final_rs001") | (pw.model_a == "PPO_final_rs001") & (pw.model_b == "DAgger")].iterrows():
    L += [f"### {r.condition}: {r.model_a} minus {r.model_b}, n={r.n_paired}",
          f"- success {r.success_a:.2f} vs {r.success_b:.2f}, diff {r.success_diff_a_minus_b:+.2f}, McNemar exact p={r.mcnemar_exact_p:.3f} ({r.a_only_success} vs {r.b_only_success} discordant)",
          f"- route completion {fmt(r,'route_completion',3)}", f"- mean speed {fmt(r,'mean_speed')} m/s",
          f"- Wh/km all episodes {fmt(r,'wh_per_km_ALL_episodes',1)}", f"- Wh/km successful-in-both {fmt(r,'wh_per_km_SUCCESS_ONLY',1)}", ""]
L += ["## PPO_v1_v4 vs DAgger (earlier PPO checkpoint, more conditions)", ""]
for _, r in pw[((pw.model_a == "DAgger") & (pw.model_b == "PPO_v1_v4")) | ((pw.model_a == "PPO_v1_v4") & (pw.model_b == "DAgger"))].iterrows():
    L.append(f"- {r.condition} ({r.model_a} minus {r.model_b}): success {r.success_a:.2f} vs {r.success_b:.2f}, McNemar p={r.mcnemar_exact_p:.3f}; "
             f"Wh/km all {fmt(r,'wh_per_km_ALL_episodes',1)}; success-only {fmt(r,'wh_per_km_SUCCESS_ONLY',1)}; speed {fmt(r,'mean_speed')}")
L += ["", "## Wh/km vs speed (SUCCESSFUL episodes only, per model linear fit; timeouts/crashes excluded)", "", md(pd.DataFrame(fits), index=False), "",
      "## Crashes per model and condition", "", md(cs[["model", "condition", "n_crashed"]].pivot(index="model", columns="condition", values="n_crashed").reindex(columns=COND_ORDER).fillna(0).astype(int)), "",
      "## Estimator error (mean_caution - true severity), pooled over DAgger and PPO models", "", md(pooled), "",
      "See the CSVs in this folder for everything else (pairwise_stats.csv, crash_overlap_*.csv, estimator_error_*.csv)."]
open(f"{OUT}/summary.md", "w", encoding="utf-8").write("\n".join(L))
print("done")

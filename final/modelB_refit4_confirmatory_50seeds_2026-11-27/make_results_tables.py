"""Model B (B_refit4) result tables from episodes/*.json.  Read-only on the run: safe to execute while the queue is running.

    python final/modelB_refit4_confirmatory_50seeds_2026-11-27/make_results_tables.py            # -> results_tables.md

Only COMPLETE seeds (all 7 conditions finished) are used, so every condition is computed on the same maps.
"""
import json
import math
from pathlib import Path

from scipy.stats import wilcoxon

HERE = Path(__file__).resolve().parent
CONDS = [("clear", 0.0), ("fog", 0.3), ("fog", 0.6), ("fog", 1.0), ("rain", 0.3), ("rain", 0.6), ("rain", 1.0)]


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d


def mean(xs): return sum(xs) / len(xs) if xs else float("nan")


def name(c): return f"{c[0]} {c[1]}" if c[0] != "clear" else "clear"


def main():
    rows = {}
    for p in (HERE / "episodes").glob("*.json"):
        j = json.loads(p.read_text(encoding="utf-8"))
        rows[(j["kind"], float(j["level"]), int(j["seed"]))] = j["row"]
    seeds = sorted({s for _, _, s in rows if all((k, l, s) in rows for k, l in CONDS)})
    n = len(seeds)
    out = [f"# Model B (B_refit4) results: {n} complete seeds ({seeds[0]}-{seeds[-1]}), {n * len(CONDS)} episodes",
           "", f"Density 0.05, horizon 1600. Complete seeds in this snapshot: {n} of 50. Episodes on disk: {len(rows)} (partly finished seeds are not used).",
           "Energy is ESTIMATED (positive-traction work, flat road, no regeneration), not measured.", "",
           "## All episodes", "",
           "| Condition | n | Success % [95% CI] | Crash % | Off-road % | Timeout % | Route | Mean speed (m/s) | Max speed (m/s) | Wh/km | Wh/km (successful only) | Wh/episode | Hard-brake events | Mean caution |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in CONDS:
        R = [rows[c + (s,)] for s in seeds]
        pct = lambda o: 100 * sum(r["outcome"] == o for r in R) / n
        lo, hi = wilson(sum(r["outcome"] == "success" for r in R), n)
        f = lambda key: mean([float(r[key]) for r in R])
        ok = mean([float(r["wh_per_km"]) for r in R if r["outcome"] == "success"])
        out.append(f"| {name(c)} | {n} | {pct('success'):.0f} [{100 * lo:.0f}-{100 * hi:.0f}] | {pct('crash'):.0f} | {pct('off_road'):.0f} | {pct('timeout'):.0f} | {f('route_completion'):.2f} | "
                   f"{f('mean_speed'):.2f} | {f('max_speed'):.2f} | {f('wh_per_km'):.1f} | {ok:.1f} | {f('energy_wh'):.1f} | {f('hard_brake_events'):.1f} | {f('mean_c_hat'):.2f} |")
    out += ["", "## Speed adaptation against clear weather, same seed", "",
            "Mean speed uses only seeds where BOTH the clear and the weather episode succeeded (removes stalls and crashes). This filter was chosen after seeing the data (post hoc) and must be reported as such.",
            "Max speed is given on the same pairs and on all seeds. p = two-sided Wilcoxon signed-rank, uncorrected, descriptive.", "",
            "| Condition vs clear | Both-success pairs | Mean speed clear -> weather | Change | Lower in | p | Max speed clear -> weather (pairs) | Change | Max speed change, all seeds |",
            "|---|---|---|---|---|---|---|---|---|"]
    for c in CONDS[1:]:
        both = [s for s in seeds if rows[("clear", 0.0, s)]["outcome"] == "success" and rows[c + (s,)]["outcome"] == "success"]
        pairs = lambda key, ss: ([float(rows[("clear", 0.0, s)][key]) for s in ss], [float(rows[c + (s,)][key]) for s in ss])
        a, b = pairs("mean_speed", both); x, y = pairs("max_speed", both); u, v = pairs("max_speed", seeds)
        out.append(f"| {name(c)} | {len(both)} | {mean(a):.2f} -> {mean(b):.2f} | {100 * (mean(b) / mean(a) - 1):+.0f}% | {sum(q < p for p, q in zip(a, b))}/{len(both)} | {wilcoxon(a, b).pvalue:.1e} | "
                   f"{mean(x):.2f} -> {mean(y):.2f} | {100 * (mean(y) / mean(x) - 1):+.0f}% | {100 * (mean(v) / mean(u) - 1):+.0f}% |")
    out += ["", "## Energy, hard braking and trip time against clear weather, same seed", "",
            "Only seeds where BOTH the clear and the weather episode succeeded (post-hoc filter, as above). Change of the pair means; p = two-sided Wilcoxon signed-rank, uncorrected, descriptive.", "",
            "| Condition vs clear | Both-success pairs | Energy per trip (Wh) | Wh/km | Hard brakes per km | Trip time (s) |",
            "|---|---|---|---|---|---|"]
    metrics = (lambda r: float(r["energy_wh"]), lambda r: float(r["wh_per_km"]),
               lambda r: float(r["hard_brake_events"]) / (float(r["distance_m"]) / 1000.0), lambda r: float(r["duration_s"]))
    for c in CONDS[1:]:
        both = [s for s in seeds if rows[("clear", 0.0, s)]["outcome"] == "success" and rows[c + (s,)]["outcome"] == "success"]
        cells = []
        for fn in metrics:
            a = [fn(rows[("clear", 0.0, s)]) for s in both]; b = [fn(rows[c + (s,)]) for s in both]
            cells.append(f"{mean(a):.1f} -> {mean(b):.1f} ({100 * (mean(b) / mean(a) - 1):+.0f}%, p={wilcoxon(a, b).pvalue:.1e})")
        out.append(f"| {name(c)} | {len(both)} | " + " | ".join(cells) + " |")
    (HERE / "results_tables.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()

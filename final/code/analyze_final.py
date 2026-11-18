"""Paired analysis of the masked-BEV evaluation (NEW 2026-11-19).  Read-only on episode JSONs.

    python final/code/analyze_final.py --episodes final/results/<dirA> [final/results/<dirB> ...] --out final/results/analysis_<name> --primary B --reference A_masked --also A
Statistics are the project's existing ones (bev_rl/adaptive/analyze_severity_eval.py helpers, unchanged): Wilson 95 % intervals, exact two-sided McNemar on discordant success pairs, seed-level bootstrap
(2,000 resamples, seed 20261116) of paired differences.  Energy: Wh/km on pairs where BOTH arms succeeded (primary), all-episode Wh/episode also reported.  Complete pairs only (same condition and seed).
Behaviour: mean speed, hard-braking share (decel < -2 m/s^2), mean |steer| command, privileged bumper gap (logging only), route completion.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from bev_rl.adaptive.analyze_severity_eval import wilson, mcnemar_exact, boot_ci


def load(dirs):
    R = {}
    for d in dirs:
        for f in Path(d).glob("episodes/*.json"):
            e = json.loads(f.read_text()); R[(e["arm"], e["weather"], e["seed"])] = e
    return R


def brake(tr):
    v = np.asarray(tr["speed"], float); return float(np.mean(np.diff(v) / 0.1 < -2.0)) if len(v) > 1 else float("nan")


def steer(tr): return float(np.mean(np.abs(tr["steer"])))


def fmt_ci(ci): return f"{ci[0]:+.2f} to {ci[1]:+.2f}"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--episodes", nargs="+", required=True); ap.add_argument("--out", type=Path, required=True); ap.add_argument("--primary", default="B"); ap.add_argument("--reference", default="A_masked"); ap.add_argument("--also", default="A")
    a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True); R = load(a.episodes); rng = np.random.default_rng(20261116)
    conds = sorted({w for (_, w, _) in R}, key=lambda c: (c.split(":")[0] != "clear", c.split(":")[0], float(c.split(":")[1])))
    arms = [x for x in dict.fromkeys((a.reference, a.also, a.primary)) if any(k[0] == x for k in R)]      # de-duplicated, order kept
    S = {"arms": arms, "conditions": {}}; md = ["# Masked-BEV evaluation (complete pairs only)\n"]
    for c in conds:
        seeds = sorted(s for (arm, w, s) in R if arm == a.primary and w == c and all((x, c, s) in R for x in arms))
        if not seeds: continue
        row = {"n": len(seeds), "V_m": R[(a.primary, c, seeds[0])]["V_m"], "arms": {}, "paired": {}}; md.append(f"## {c} (V = {row['V_m'] if row['V_m'] is None else round(row['V_m'], 1)} m, n = {len(seeds)} paired seeds)\n")
        md.append("| Arm | Success (Wilson) | succ/crash/off/timeout | Route compl. | Speed m/s | Duration s | Hard-brake | |steer| | Min gap m | Wh/km (all) | Wh/episode |\n|---|---|---|---|---|---|---|---|---|---|---|")
        for x in arms:
            E = [R[(x, c, s)] for s in seeds]; k = sum(e["outcome"] == "success" for e in E); lo, hi = wilson(k, len(E)); oc = [sum(e["outcome"] == o for e in E) for o in ("success", "crash", "off_road", "timeout")]
            gaps = [e["min_gap_m"] for e in E if e["min_gap_m"] is not None]
            r = {"success": k, "wilson": [lo, hi], "outcomes": oc, "route_completion": float(np.mean([e["route_completion"] for e in E])), "speed": float(np.mean([e["mean_speed"] for e in E])), "speed_sd": float(np.std([e["mean_speed"] for e in E], ddof=1)),
                 "duration_s": float(np.mean([e["duration_s"] for e in E])), "hard_brake": float(np.nanmean([brake(e["trace"]) for e in E])), "abs_steer": float(np.mean([steer(e["trace"]) for e in E])), "min_gap": float(np.mean(gaps)) if gaps else None,
                 "wh_per_km_all": float(np.mean([e["wh_per_km"] for e in E])), "wh_per_episode_all": float(np.mean([e["energy_wh"] for e in E]))}
            row["arms"][x] = r
            md.append(f"| {x} | {k}/{len(E)} ({lo:.2f}-{hi:.2f}) | {'/'.join(map(str, oc))} | {r['route_completion']:.3f} | {r['speed']:.2f} | {r['duration_s']:.1f} | {r['hard_brake']:.3f} | {r['abs_steer']:.2f} | {r['min_gap'] if r['min_gap'] is None else round(r['min_gap'], 1)} | {r['wh_per_km_all']:.1f} | {r['wh_per_episode_all']:.1f} |")
        for ref in (a.reference, a.also):
            if ref not in arms or ref == a.primary: continue
            sp = [R[(a.primary, c, s)]["outcome"] == "success" for s in seeds]; sr = [R[(ref, c, s)]["outcome"] == "success" for s in seeds]
            b = sum(1 for p, q in zip(sp, sr) if p and not q); cc = sum(1 for p, q in zip(sp, sr) if q and not p)           # b: primary-only success, cc: reference-only success
            both = [s for s in seeds if R[(a.primary, c, s)]["outcome"] == "success" and R[(ref, c, s)]["outcome"] == "success"]
            def diff(key): return np.array([R[(a.primary, c, s)][key] - R[(ref, c, s)][key] for s in seeds], float)
            p = {"reference": ref, "primary_only_success": b, "reference_only_success": cc, "mcnemar_p": mcnemar_exact(b, cc), "n_both_success": len(both),
                 "d_success_rate": float(np.mean(sp) - np.mean(sr)), "d_route_completion": [float(diff("route_completion").mean()), boot_ci(diff("route_completion"), rng)], "d_speed": [float(diff("mean_speed").mean()), boot_ci(diff("mean_speed"), rng)]}
            if both:
                dw = np.array([R[(a.primary, c, s)]["wh_per_km"] - R[(ref, c, s)]["wh_per_km"] for s in both]); de = np.array([R[(a.primary, c, s)]["energy_wh"] - R[(ref, c, s)]["energy_wh"] for s in both])
                p["d_wh_per_km_both_success"] = [float(dw.mean()), boot_ci(dw, rng), float(100 * dw.mean() / np.mean([R[(ref, c, s)]["wh_per_km"] for s in both]))]; p["d_wh_per_episode_both_success"] = [float(de.mean()), boot_ci(de, rng)]
            row["paired"][ref] = p
            md.append(f"\n**{a.primary} vs {ref}:** primary-only success {b}, reference-only {cc}, exact McNemar p = {p['mcnemar_p']:.3f}; d speed {p['d_speed'][0]:+.2f} m/s ({fmt_ci(p['d_speed'][1])}); d route completion {p['d_route_completion'][0]:+.3f}"
                      + (f"; d Wh/km (both success, n={len(both)}) {p['d_wh_per_km_both_success'][0]:+.1f} ({fmt_ci(p['d_wh_per_km_both_success'][1])}), {p['d_wh_per_km_both_success'][2]:+.1f} %" if both else ""))
        md.append(""); S["conditions"][c] = row
    (a.out / "summary.json").write_text(json.dumps(S, indent=1)); (a.out / "tables.md").write_text("\n".join(md)); print("\n".join(md))


if __name__ == "__main__":
    main()

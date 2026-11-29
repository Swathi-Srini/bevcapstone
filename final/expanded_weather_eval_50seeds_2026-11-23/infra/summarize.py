"""Progress, daily reports, summaries, comparison tables and the final report for the expanded weather evaluation.  Reads only episodes/*.json, attempts.jsonl, failed/, resource_usage.csv.

    python final/expanded_weather_eval_50seeds_2026-11-23/infra/summarize.py          (regenerates every table from whatever has finished so far)
Nothing is invented: Model B estimation columns are derived from the per-step trace the original script already records.
"""
import csv
import json
import math
import statistics as st
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

OUT = C.OUT
CONT = ["route_completion", "mean_speed", "max_speed", "steps", "duration_s", "energy_wh", "wh_per_km", "hard_brake_events", "min_gap_m", "mean_c_hat"]


def utc(t=None): return datetime.fromtimestamp(t if t else time.time(), timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
def cname(k, l): return "clear" if k == "clear" else f"{k} {l}"
def pct(x): return f"{100 * x:.1f}%"
def fmt(x, d=2): return "" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{d}f}"
def hhmm(s): return f"{int(s // 3600)} h {int(s % 3600 // 60)} min"


def ms(vals):
    v = [float(x) for x in vals if x is not None and x != ""]
    return (len(v), st.mean(v) if v else float("nan"), st.stdev(v) if len(v) > 1 else float("nan"))


# ---------------------------------------------------------------------------------------------------------------- progress
def counts(recs):
    by_m = defaultdict(int); by_c = defaultdict(int); by_mc = defaultdict(int)
    for r in recs: by_m[r["model"]] += 1; by_c[cname(r["kind"], r["level"])] += 1; by_mc[(r["model"], cname(r["kind"], r["level"]))] += 1
    return by_m, by_c, by_mc


def eta(recs, sup, workers):
    rt = defaultdict(list)
    for r in recs: rt[r["model"]].append(r["runtime_s"])
    by_m, _, _ = counts(recs); per = len(C.CONDS) * len(C.SEEDS); rem_s = 0.0
    for m in C.MODEL_ORDER:
        mean = st.mean(rt[m]) if len(rt[m]) >= 3 else C.PRIOR_RUNTIME_S[m]; rem_s += (per - by_m[m]) * mean
    return rem_s / max(1, workers)   # worker-seconds / workers; failed episodes would add to it


def progress_dict(recs, sup, t0):
    by_m, by_c, _ = counts(recs); n = len(recs); el = time.time() - t0 if t0 else 0
    workers = len(sup.running) if sup else 0; target_w = max(1, workers)
    runtimes = [r["runtime_s"] for r in recs]; recent = [r for r in recs if r["end_utc"] >= utc(time.time() - 6 * 3600)]
    thr = (len(recent) / 6.0) if el > 6 * 3600 else (n / (el / 3600) if el > 0 else 0.0)
    rem = eta(recs, sup, target_w); last = getattr(sup, "last_res", {}) if sup else {}
    outc = defaultdict(int)
    for r in recs: outc[r["row"]["outcome"]] += 1
    return dict(updated_utc=utc(), started_utc=utc(t0) if t0 else None, elapsed_h=round(el / 3600, 2), deadline_utc=utc(t0 + 5 * 86400) if t0 else None, total_target=C.TARGET, completed=n,
                failed=len(sup.failed) if sup else 0, pending=C.TARGET - n - (len(sup.failed) if sup else 0), percent_completed=round(100 * n / C.TARGET, 2),
                completed_by_model={m: by_m[m] for m in C.MODEL_ORDER}, completed_by_condition={cname(k, l): by_c[cname(k, l)] for k, l in C.CONDS}, outcomes_so_far=dict(outc),
                current_workers=workers, running=sorted(sup.running) if sup else [], avg_runtime_s=round(st.mean(runtimes), 1) if runtimes else None, throughput_eps_per_hour=round(thr, 2),
                estimated_remaining_h=round(rem / 3600, 1), estimated_finish_utc=utc(time.time() + rem) if rem else None, ESTIMATE_NOTE="estimate from measured mean runtimes and the current worker count; not an actual completion time",
                meets_deadline_if_estimate_holds=(el + rem) <= 5 * 86400, blocked=bool(sup.blocked) if sup else False, resources_latest=last,
                peak_worker_rss_gb=round(getattr(sup, "peak_worker_gb", 0.0), 2) if sup else None)


def write_progress(recs, sup, t0):
    p = progress_dict(recs, sup, t0); C.atomic_write(OUT / "progress.json", json.dumps(p, indent=1))
    L = [f"# Progress: expanded weather evaluation (updated {p['updated_utc']})", "",
         f"- **Completed {p['completed']} / {p['total_target']} ({p['percent_completed']}%)**; failed {p['failed']}; pending {p['pending']}",
         f"- Started {p['started_utc']} UTC; deadline (5 days) {p['deadline_utc']} UTC; elapsed {p['elapsed_h']} h",
         f"- Workers now: {p['current_workers']}; average runtime per episode {fmt(p['avg_runtime_s'], 0)} s; throughput {p['throughput_eps_per_hour']} episodes/h",
         f"- **ESTIMATED** remaining {p['estimated_remaining_h']} h -> estimated finish {p['estimated_finish_utc']} UTC (an estimate, not an actual completion); deadline achievable if it holds: {p['meets_deadline_if_estimate_holds']}",
         f"- Resources (latest sample): {p['resources_latest']}; peak summed worker RAM {p['peak_worker_rss_gb']} GB",
         f"- Blocked: {p['blocked']}", "", "| Model | completed / 350 |", "|---|---|"]
    L += [f"| {m} | {p['completed_by_model'][m]} |" for m in C.MODEL_ORDER]
    L += ["", "| Condition | completed / 200 |", "|---|---|"] + [f"| {k} | {v} |" for k, v in p["completed_by_condition"].items()]
    L += ["", f"Outcomes so far: {p['outcomes_so_far']}", "", "Running now: " + (", ".join(p["running"]) or "none")]
    fl = [json.loads(x.read_text()) for x in (OUT / "failed").glob("*.json")]
    if fl: L += ["", "## Failed episodes (not counted as results)"] + [f"- {f['key']}: {f['last_error'][:200]}" for f in fl]
    C.atomic_write(OUT / "PROGRESS.md", "\n".join(L) + "\n")


def one_line(recs, sup):
    p = progress_dict(recs, sup, sup.t0)
    return (f"HOURLY: {p['completed']}/{p['total_target']} ({p['percent_completed']}%) failed={p['failed']} workers={p['current_workers']} avg_runtime={p['avg_runtime_s']}s "
            f"thr={p['throughput_eps_per_hour']}/h ETA(estimate)={p['estimated_remaining_h']}h RAM_avail={p['resources_latest'].get('mem_avail_gb')}GB CPU={p['resources_latest'].get('cpu_pct')}%")


def write_daily(d, recs, sup, t0):
    lo, hi = utc(t0 + (d - 1) * 86400), utc(t0 + d * 86400); day = [r for r in recs if lo <= r["end_utc"] < hi]
    n = len(recs); p = progress_dict(recs, sup, t0); by_m, by_c, by_mc = counts(day)
    att = [json.loads(x) for x in open(OUT / "attempts.jsonl", encoding="utf-8")] if (OUT / "attempts.jsonl").exists() else []
    dfail = [a for a in att if a["status"] != "ok" and lo <= a["end_utc"] < hi]
    L = [f"# Day {d} report (window {lo} -> {hi} UTC; written {utc()})", "", f"1. Episodes completed during this day: **{len(day)}**", f"2. Cumulative completed: **{n} / {C.TARGET}**",
         f"3. Percentage of total: **{100 * n / C.TARGET:.1f}%**", "", "4. Breakdown (this day / cumulative)", "", "| Model | this day | cumulative |", "|---|---|---|"]
    cm, cc, _ = counts(recs)
    L += [f"| {m} | {by_m[m]} | {cm[m]} |" for m in C.MODEL_ORDER] + ["", "| Condition | this day | cumulative |", "|---|---|---|"] + [f"| {cname(k, l)} | {by_c[cname(k, l)]} | {cc[cname(k, l)]} |" for k, l in C.CONDS]
    L += ["", f"5. Failures and recovery: {len(dfail)} failed attempts this day; episodes permanently failed so far: {p['failed']}; supervisor (re)starts so far: {len(sup.state.get('supervisor_starts', [])) if sup else '?'}"]
    L += [f"   - {a['key']} attempt {a['attempt']}: {str(a['error'])[:160]}" for a in dfail[:20]]
    rt = [r["runtime_s"] for r in day]
    L += ["", f"6. Average runtime of episodes finished this day: {fmt(st.mean(rt), 0) if rt else 'n/a'} s (all-time {p['avg_runtime_s']} s)", f"7. Current throughput: {p['throughput_eps_per_hour']} episodes/h ({len(day) / 24:.2f}/h over this day), workers {p['current_workers']}",
          f"8. ESTIMATED remaining {p['estimated_remaining_h']} h; estimated finish {p['estimated_finish_utc']} UTC (estimate only)", f"9. Five-day deadline ({p['deadline_utc']} UTC) achievable if the estimate holds: **{p['meets_deadline_if_estimate_holds']}**",
          f"   Resources latest: {p['resources_latest']}"]
    if not p["meets_deadline_if_estimate_holds"]: L += ["", "**WARNING: at the measured throughput the full matrix will NOT finish within five days.** Measured reason: see throughput and per-model runtimes above."]
    C.atomic_write(OUT / "daily_reports" / f"day_{d}.md", "\n".join(L) + "\n")


# ---------------------------------------------------------------------------------------------------------------- summaries
def mcnemar_p(b, c):
    n = b + c
    if n == 0: return 1.0
    k = min(b, c); return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def summarise(rows):
    g = defaultdict(list)
    for r in rows: g[(r["model"], r["weather"], r["severity"])].append(r)
    out = []
    for m in C.MODEL_ORDER:
        for k, l in C.CONDS:
            x = g.get((m, k, l), []); n = len(x)
            if not n: continue
            s = sum(1 for r in x if r["success"]); cr = sum(1 for r in x if r["collision"]); orr = sum(1 for r in x if r["off_road"]); to = sum(1 for r in x if r["timeout"])
            lo, hi = C.wilson(s, n); d = dict(model=m, weather=k, severity=l, n=n, success=s, success_rate=s / n, success_ci95_lo=lo, success_ci95_hi=hi, crash=cr, crash_rate=cr / n, off_road=orr, off_road_rate=orr / n, timeout=to, timeout_rate=to / n)
            for c in CONT:
                nn, mu, sd = ms([r.get(c) for r in x]); d[c + "_n"] = nn; d[c + "_mean"] = mu; d[c + "_sd"] = sd
            out.append(d)
    return out


def write_csv(path, rows, cols=None):
    import io
    cols = cols or list(rows[0].keys()) if rows else []
    buf = io.StringIO(); w = csv.DictWriter(buf, cols, lineterminator="\n"); w.writeheader(); w.writerows(rows); C.atomic_write(path, buf.getvalue())


def tables(rows, summ):
    S = {(d["model"], d["weather"], d["severity"]): d for d in summ}; L = []
    L += ["## Success rate (successes/n, Wilson 95% CI)", "", "| Model | " + " | ".join(cname(k, l) for k, l in C.CONDS) + " |", "|---|" + "---|" * len(C.CONDS)]
    for m in C.MODEL_ORDER:
        L.append(f"| {m} | " + " | ".join((f"{S[(m, k, l)]['success']}/{S[(m, k, l)]['n']} = {pct(S[(m, k, l)]['success_rate'])} [{pct(S[(m, k, l)]['success_ci95_lo'])}, {pct(S[(m, k, l)]['success_ci95_hi'])}]" if (m, k, l) in S else "n/a") for k, l in C.CONDS) + " |")
    for title, key, cols in [("Crash rate", "crash_rate", None), ("Off-road rate", "off_road_rate", None), ("Timeout rate (neither arrived, crashed nor left the road in 1,600 steps)", "timeout_rate", None)]:
        L += ["", f"## {title}", "", "| Model | " + " | ".join(cname(k, l) for k, l in C.CONDS) + " |", "|---|" + "---|" * len(C.CONDS)]
        L += [f"| {m} | " + " | ".join((pct(S[(m, k, l)][key]) if (m, k, l) in S else "n/a") for k, l in C.CONDS) + " |" for m in C.MODEL_ORDER]
    for c, title in [("mean_speed", "Mean speed (m/s), mean ± sd over episodes"), ("route_completion", "Route completion, mean ± sd"), ("max_speed", "Max speed (m/s), mean ± sd"), ("steps", "Episode length (steps), mean ± sd"),
                     ("hard_brake_events", "Hard-brake events per episode, mean ± sd"), ("wh_per_km", "Traction energy Wh/km, mean ± sd")]:
        L += ["", f"## {title}", "", "| Model | " + " | ".join(cname(k, l) for k, l in C.CONDS) + " |", "|---|" + "---|" * len(C.CONDS)]
        L += [f"| {m} | " + " | ".join((f"{fmt(S[(m, k, l)][c + '_mean'])} ± {fmt(S[(m, k, l)][c + '_sd'])}" if (m, k, l) in S else "n/a") for k, l in C.CONDS) + " |" for m in C.MODEL_ORDER]
    # severity trends (fog and rain are NOT equivalent at equal severity: see weather_visibility_horizon in weather_utils.py)
    L += ["", "## Severity trend (success rate vs severity; fog and rain severities are generator-normalised and not physically equal)", ""]
    for kind in ("fog", "rain"):
        L += [f"### {kind}", "", "| Model | 0 (clear) | 0.3 | 0.6 | 1.0 |", "|---|---|---|---|---|"]
        for m in C.MODEL_ORDER:
            cells = [S.get((m, "clear", 0.0))] + [S.get((m, kind, l)) for l in (0.3, 0.6, 1.0)]
            L.append(f"| {m} | " + " | ".join((f"{d['success']}/{d['n']} ({pct(d['success_rate'])})" if d else "n/a") for d in cells) + " |")
        L.append("")
    # paired comparison: same seeds for every model and condition
    ok = {(r["model"], r["weather"], r["severity"], r["seed"]): r["success"] for r in rows}
    L += ["## Paired comparison of success (same seeds; exact McNemar test, two-sided; NOT corrected for the many comparisons)", "", "| Condition | pair | seeds in common | only first succeeds | only second succeeds | p |", "|---|---|---|---|---|---|"]
    for k, l in C.CONDS:
        for a, b in [("B", "A"), ("B", "BC_clear"), ("B", "BC_sparse"), ("A", "BC_sparse"), ("A", "BC_clear"), ("B_refit", "B"), ("B_refit", "A"), ("B_refit", "BC_clear"), ("B_refit", "BC_sparse")]:
            seeds = [s for s in C.SEEDS if (a, k, l, s) in ok and (b, k, l, s) in ok]
            if not seeds: continue
            x = sum(1 for s in seeds if ok[(a, k, l, s)] and not ok[(b, k, l, s)]); y = sum(1 for s in seeds if ok[(b, k, l, s)] and not ok[(a, k, l, s)])
            L.append(f"| {cname(k, l)} | {a} vs {b} | {len(seeds)} | {x} | {y} | {mcnemar_p(x, y):.3f} |")
    return "\n".join(L) + "\n"


def model_b_estimation(rows):
    Bm = [r for r in rows if r["model"].startswith("B")]; out = []
    for k, l in C.CONDS:
        x = [r for r in Bm if r["weather"] == k and r["severity"] == l]
        if not x: continue
        cls = [r["est_class_mode"] for r in x]; right = sum(1 for c in cls if c == k)
        d = dict(condition=cname(k, l), n=len(x), true_class=k, episodes_mode_class_correct=right, mode_class_accuracy=right / len(x), frac_steps_clear=ms([r["est_frac_clear"] for r in x])[1], frac_steps_fog=ms([r["est_frac_fog"] for r in x])[1],
                 frac_steps_rain=ms([r["est_frac_rain"] for r in x])[1], mean_caution_c=ms([r["est_mean_c"] for r in x])[1], sd_of_episode_mean_c=ms([r["est_mean_c"] for r in x])[2], max_caution_c=ms([r["est_max_c"] for r in x])[1],
                 mean_est_fog_severity=ms([r["est_mean_fog_sev"] for r in x])[1], mean_est_rain_severity=ms([r["est_mean_rain_sev"] for r in x])[1], true_severity=l, mean_speed=ms([r["mean_speed"] for r in x])[1])
        out.append(d)
    return out


def failed_report(recs):
    att = [json.loads(x) for x in open(OUT / "attempts.jsonl", encoding="utf-8")] if (OUT / "attempts.jsonl").exists() else []
    bad = [a for a in att if a["status"] != "ok"]; fl = [json.loads(x.read_text()) for x in (OUT / "failed").glob("*.json")]
    L = ["# Failed-run report", "", f"- Infrastructure-failed attempts: {len(bad)}; episodes permanently failed (no result): {len(fl)}", "- Episode outcomes 'crash', 'off_road' and 'timeout' are normal results, not failed runs; they are in the summary.", ""]
    if fl: L += ["## Permanently failed (NOT in any summary)"] + [f"- {f['key']} ({f['attempts']} attempts): {f['last_error'][:300]}" for f in fl] + [""]
    if bad: L += ["## All failed attempts"] + [f"- {a['end_utc']} {a['key']} try {a['attempt']} rc={a['rc']} runtime={a['runtime_s']}s log={a['log']}: {str(a['error'])[:250]}" for a in bad]
    else: L += ["No failed attempts."]
    C.atomic_write(OUT / "failed_runs_report.md", "\n".join(L) + "\n")


def runtime_report(recs, sup, t0):
    res = list(csv.DictReader(open(OUT / "resource_usage.csv"))) if (OUT / "resource_usage.csv").exists() else []
    L = ["# Runtime and hardware report", "", "Hardware: Intel i7-1360P (12 cores / 16 threads), 13.7 GB RAM, no CUDA GPU (Intel Iris Xe only); everything runs on CPU (torch CPU build).", ""]
    el = max((datetime.fromisoformat(r["end_utc"].replace("Z", "+00:00")) for r in recs), default=None)
    if recs and t0: L += [f"- Started {utc(t0)} UTC; last episode finished {el.strftime('%Y-%m-%dT%H:%M:%SZ')} UTC; wall time {hhmm((el.timestamp() - t0))}", f"- Episodes completed: {len(recs)} / {C.TARGET}"]
    L += ["", "| Model | episodes | mean runtime (s) | sd | max | mean peak RAM per worker (GB) |", "|---|---|---|---|---|---|"]
    for m in C.MODEL_ORDER:
        x = [r for r in recs if r["model"] == m]
        if x: n, mu, sd = ms([r["runtime_s"] for r in x]); L.append(f"| {m} | {n} | {fmt(mu, 0)} | {fmt(sd, 0)} | {max(r['runtime_s'] for r in x):.0f} | {fmt(ms([r.get('peak_rss_gb') for r in x])[1])} |")
    if res:
        L += ["", f"Samples: {len(res)} (one per minute).  Max workers seen: {max(int(r['workers']) for r in res)}.  Min available RAM: {min(float(r['mem_avail_gb']) for r in res):.2f} GB.  Max summed worker RSS: {max(float(r['worker_rss_gb']) for r in res):.2f} GB.  Mean CPU: {st.mean(float(r['cpu_pct']) for r in res):.0f}%."]
    C.atomic_write(OUT / "runtime_hardware_report.md", "\n".join(L) + "\n")


def regenerate(recs=None, sup=None, t0=None):
    recs = recs if recs is not None else C.load_records(); rows = C.write_raw_csv(recs)
    if not rows: return None, None, None
    summ = summarise(rows); write_csv(OUT / "summary_by_model_condition.csv", summ)
    tb = tables(rows, summ); C.atomic_write(OUT / "comparison_tables.md", "# Comparison tables (generated from episodes_raw.csv)\n\n" + tb)
    est = model_b_estimation(rows)
    if est:
        write_csv(OUT / "model_B_weather_estimation.csv", est)
        L = ["# Model B weather-estimation analysis", "", "Derived from the per-step trace stored in each Model B episode JSON (`trace.kind_hat`: 0 clear / 1 fog / 2 rain; `trace.c_hat`: caution c = predicted level of the predicted kind, 0 if clear).", "",
             "| Condition | n | episodes with correct modal class | frac steps clear/fog/rain | mean caution c | mean est. fog sev | mean est. rain sev | mean speed |", "|---|---|---|---|---|---|---|---|"]
        L += [f"| {d['condition']} | {d['n']} | {d['episodes_mode_class_correct']}/{d['n']} | {fmt(d['frac_steps_clear'])}/{fmt(d['frac_steps_fog'])}/{fmt(d['frac_steps_rain'])} | {fmt(d['mean_caution_c'])} | {fmt(d['mean_est_fog_severity'])} | {fmt(d['mean_est_rain_severity'])} | {fmt(d['mean_speed'])} |" for d in est]
        C.atomic_write(OUT / "model_B_weather_estimation.md", "\n".join(L) + "\n")
    failed_report(recs); runtime_report(recs, sup, t0 or (json.loads((OUT / "state.json").read_text())["start_epoch"] if (OUT / "state.json").exists() else None))
    return rows, summ, est


def finalize(t0, sup):
    rows, summ, est = regenerate(None, sup, t0)
    if not rows: return
    n = len(rows); missing = C.TARGET - n
    L = ["# Final evaluation report: 4 models x 7 weather conditions x 50 seeds (MetaDrive 0.4.3)", "", f"Generated {utc()} UTC. Episodes completed: **{n} / {C.TARGET}**" + (f" (**{missing} missing: see failed_runs_report.md**)" if missing else "") + ".", "",
         "## Protocol", "- Models: A = `ppo_bev_adaptive_safety_v1.zip` (BC-init PPO, teammate); B = `e2e_sevB/best.pt` + `estimator.json` (DAgger, image-estimated caution); BC clear = `bc_clear_5eps_without_traffic.pt`; BC sparse = `bc_sparse_traffic_5eps.pt`. SHA-256 verified before the run (config/eval_config.json).",
         "- Conditions: clear; fog 0.3 / 0.6 / 1.0; rain 0.3 / 0.6 / 1.0. Seeds 5200-5209 and 6040-6079 (same 50 for every model and condition). Density 0.05, horizon 1600 steps, step 0.1 s. Every episode re-run in this directory; no earlier results mixed in.",
         "- Each model keeps its own existing perception setup (documented in config/differences_between_models.md): A and both BC models use the RL Model A script (YOLO 320 px, stereo scale 0.5); B uses its own script (full resolution, stereo speckle fix, image-estimated caution). Model A's BEV builder is given the weather's visibility horizon; Model B and the BC models are not.",
         "- Outcomes: success = arrived; crash; off_road; timeout. Success CIs are Wilson 95%. Paired tests are exact McNemar, uncorrected.", ""]
    L += [(OUT / "comparison_tables.md").read_text(encoding="utf-8").split("\n", 2)[2], "", (OUT / "model_B_weather_estimation.md").read_text(encoding="utf-8") if (OUT / "model_B_weather_estimation.md").exists() else "",
          (OUT / "failed_runs_report.md").read_text(encoding="utf-8"), (OUT / "runtime_hardware_report.md").read_text(encoding="utf-8"),
          "## Reproduce", "```", f"cd {C.ROOT}", f"{C.PY} final/expanded_weather_eval_50seeds_2026-11-23/infra/eval_queue.py --workers 1   # resumes; worker count via control.json", "```"]
    C.atomic_write(OUT / "FINAL_REPORT.md", "\n".join(L) + "\n")
    print("finalisation written", flush=True)


if __name__ == "__main__":
    regenerate(); print("summaries regenerated from the finished episodes")

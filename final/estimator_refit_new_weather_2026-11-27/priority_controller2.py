"""Priority controller v2 (user decision 2026-11-27, deadline 2026-11-30 evening): attempt-2 estimator refit  >  refit2 evaluation (only if gates pass)  >  caution ablation (15 seeds)  >  remaining baselines.
Max 2 workers in total (RAM).  While chain2 collects features all queues get 0 workers and idle supervisors are stopped (so they reload their plans later).  It never kills a running evaluation.
"""
import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import psutil

ROOT = Path(r"D:\bev_Fresh\bevcapstone_phase3_push"); F = ROOT / "final"; PY = r"D:\bev_Fresh\bevcapstone\venv\Scripts\python.exe"
D = F / "estimator_refit_new_weather_2026-11-27"
OUTS = {"main": F / "expanded_weather_eval_50seeds_2026-11-23", "refit2": F / "modelB_refit2_estimator_eval_2026-11-27", "ablation": F / "modelB_caution_ablation_2026-11-27", "acap": F / "modelA_speedcap_control_2026-11-27" / "results", "refit3": F / "modelB_refit3_estimator_eval_2026-11-27", "raintest": F / "modelB_rain_oracle_test_2026-11-27", "refit4": F / "modelB_refit4_confirmatory_50seeds_2026-11-27"}
QUEUE = str(OUTS["main"] / "infra" / "eval_queue.py")


def log(m):
    with open(D / "logs" / "priority2.log", "a", encoding="utf-8") as f: f.write(f"[{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%SZ')}] {m}\n")


def finished(name):
    try: j = json.loads((OUTS[name] / "progress.json").read_text()); return j["completed"] + j["failed"] >= j["total_target"]
    except Exception: return False


def sup_pid(name):
    try:
        pid = int((OUTS[name] / "supervisor.lock").read_text().split()[0])
        return pid if psutil.pid_exists(pid) and "eval_queue" in " ".join(psutil.Process(pid).cmdline()) else None
    except Exception: return None


def busy():
    return any("run_eval" in " ".join(p.info["cmdline"] or []) and "python" in (p.info["name"] or "").lower() for p in psutil.process_iter(["cmdline", "name"]))


def start(name):
    env = dict(os.environ, PYTHONUNBUFFERED="1", SDL_VIDEODRIVER="dummy"); env.pop("EVAL_PROFILE", None)
    if name != "main": env["EVAL_PROFILE"] = name
    out = open(OUTS[name] / f"supervisor_{name}_ctl.out", "a")
    subprocess.Popen([PY, QUEUE, "--workers", "0"], cwd=str(ROOT), env=env, stdout=out, stderr=subprocess.STDOUT, creationflags=0x00000008 | 0x00000200 | 0x08000000)
    log(f"started {name} supervisor")


def setw(name, n):
    f = OUTS[name] / "control.json"; cur = {}
    try: cur = json.loads(f.read_text())
    except Exception: pass
    if cur.get("workers") != n: f.write_text(json.dumps({"workers": n, "min_free_gb": 2.0})); log(f"{name}: workers -> {n}")


def abl_count():
    import glob
    n = 0
    for p in glob.glob(str(OUTS["ablation"] / "episodes" / "*__fog_*__s*.json")):
        try: n += int(p.rsplit("__s", 1)[1].split(".")[0]) <= 5209
        except Exception: pass
    return n


def ensure_dirs(name):
    for s in ("episodes", "failed", "daily_reports", "config", "logs/attempts"): (OUTS[name] / s).mkdir(parents=True, exist_ok=True)


last = None; log("controller2 start")
while True:
    chain = (D / "logs" / "chain2.log").read_text(errors="replace") if (D / "logs" / "chain2.log").exists() else ""
    failed = ("GATES FAILED" in chain) or ("incomplete after retries" in chain); passed = "gates passed; pin file written" in chain
    collecting = not (failed or passed)
    ch3 = (D / "logs" / "chain3.log").read_text(errors="replace") if (D / "logs" / "chain3.log").exists() else ""
    c3_started = "chain3 start" in ch3; failed3 = (("GATES FAILED" in ch3) or ("incomplete after retries" in ch3)) and ("USER OVERRIDE: evaluate" not in ch3); passed3 = ("gates passed; pin file written" in ch3) or ("USER OVERRIDE: evaluate" in ch3)
    ch4 = (D / "logs" / "chain4.log").read_text(errors="replace") if (D / "logs" / "chain4.log").exists() else ""
    c4_started = "chain4 start" in ch4; gates_failed4 = "GATES FAILED (attempt 4)" in ch4; failed4 = gates_failed4 or ("incomplete after retries" in ch4); passed4 = "gates passed; pin file written (attempt 4" in ch4
    passed3 = passed3 or gates_failed4   # pre-registered fallback: the 50-seed run uses attempt 3
    collecting3 = (c3_started and not (failed3 or passed3)) or (c4_started and not (failed4 or passed4))
    refit4_todo = passed4 and not finished("refit4")
    refit3_todo = passed3 and not finished("refit3")
    refit2_todo = passed and not finished("refit2"); abl_todo = False   # user: finish sooner. stop rule fixed on 2026-11-27 before the arms were compared: seeds 5200-5209 (10 seeds x 3 fog levels x 2 arms = 60 episodes)
    w = {"main": 0, "refit2": 0, "ablation": 0, "acap": 0, "refit3": 0, "raintest": 0, "refit4": 0}
    rt_todo = False   # user 2026-11-27: only the estimator and the 50-seed evaluation remain; everything else is stopped
    acap_todo = False
    if rt_todo and not collecting: w["raintest"] = (1 if ("collect features_heldout3 attempt" in ch3 or "collect features_heldout4 attempt" in ch4) else 0) if collecting3 else 2   # one worker next to the collector, started only after the collector has begun (chain3 waits for idle evaluations before it collects)
    elif not collecting and not collecting3:
        if refit4_todo: w["refit4"] = 2
        elif refit3_todo: w["refit3"] = 2
        elif refit2_todo: w["refit2"] = 2
        elif abl_todo: w["ablation"] = 2
        elif acap_todo: w["acap"] = 2
        else: pass
    state = (collecting, failed, passed, refit2_todo, abl_todo, acap_todo, collecting3, passed3, failed3)
    if state != last: log(f"state collecting={collecting} failed={failed} passed={passed} -> {w}"); last = state
    if collecting:
        if not busy():
            for n in ("ablation", "main"):   # idle supervisors are stopped so they reload their plan (ablation: 15 seeds) later
                p = sup_pid(n)
                if p: psutil.Process(p).kill(); log(f"stopped idle {n} supervisor {p}")
    elif True:
        ensure_dirs("raintest"); ensure_dirs("ablation"); ensure_dirs("acap"); ensure_dirs("refit2") if passed else None; ensure_dirs("refit3") if passed3 else None; ensure_dirs("refit4") if passed4 else None
        # a supervisor is started only for the queue that is currently allowed to run (RAM)
        for n, k in w.items():
            if k > 0 and not sup_pid(n): start(n)
    for k, n in w.items():
        if OUTS[k].exists(): setw(k, n)
    time.sleep(120)

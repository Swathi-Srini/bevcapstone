"""Priority controller (user decision 2026-11-27): Model B refit  >  caution ablation arms  >  baselines (main queue).   Max 2 workers in total (RAM: ~4.5 GB per worker on a 13.7 GB machine).

Every 2 minutes it (1) decides how many workers each queue may use and writes that into the queues' control.json, (2) makes sure the needed supervisors are alive (each supervisor refuses to start twice).
  while the estimator refit chain is still collecting / fitting (RAM is needed for the collector): all queues 0 workers
  refit running and ablation running: 1 + 1;  one of them finished: the other gets 2;  both finished (or the refit could not start because a gate failed): main queue (baselines) gets 2.
It never kills an evaluation; a lowered worker count only stops NEW episodes from starting.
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
OUTS = {"main": F / "expanded_weather_eval_50seeds_2026-11-23", "refit": F / "modelB_refit_estimator_eval_2026-11-27", "ablation": F / "modelB_caution_ablation_2026-11-27"}
QUEUE = str(F / "expanded_weather_eval_50seeds_2026-11-23" / "infra" / "eval_queue.py")


def log(m):
    with open(D / "logs" / "priority.log", "a", encoding="utf-8") as f: f.write(f"[{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%SZ')}] {m}\n")


def finished(name):
    p = OUTS[name] / "progress.json"
    try: j = json.loads(p.read_text()); return j["completed"] + j["failed"] >= j["total_target"]
    except Exception: return False


def alive(name):
    lock = OUTS[name] / "supervisor.lock"
    try:
        pid = int(lock.read_text().split()[0]); return psutil.pid_exists(pid) and "eval_queue" in " ".join(psutil.Process(pid).cmdline())
    except Exception: return False


def start(name):
    env = dict(os.environ, PYTHONUNBUFFERED="1", SDL_VIDEODRIVER="dummy"); env.pop("EVAL_PROFILE", None)
    if name != "main": env["EVAL_PROFILE"] = name
    OUTS[name].mkdir(exist_ok=True); out = open(OUTS[name] / f"supervisor_{name}_ctl.out", "a");
    subprocess.Popen([PY, QUEUE, "--workers", "0"], cwd=str(ROOT), env=env, stdout=out, stderr=subprocess.STDOUT, creationflags=0x00000008 | 0x00000200 | 0x08000000)
    log(f"started {name} supervisor")


def setw(name, n):
    f = OUTS[name] / "control.json"; cur = {}
    try: cur = json.loads(f.read_text())
    except Exception: pass
    if cur.get("workers") != n:
        OUTS[name].mkdir(exist_ok=True); f.write_text(json.dumps({"workers": n, "min_free_gb": 2.0})); log(f"{name}: workers -> {n}")


last = None
log("controller start")
while True:
    chain = (D / "logs" / "chain.log").read_text(errors="replace") if (D / "logs" / "chain.log").exists() else ""
    dead = ("GATES FAILED" in chain) or ("incomplete after retries" in chain)
    started = "refit queue launched" in chain
    collecting = not (started or dead)
    refit_done = dead or finished("refit"); abl_done = finished("ablation")
    w = {"main": 0, "refit": 0, "ablation": 0}
    if not collecting:
        if not refit_done and not abl_done: w.update(refit=1, ablation=1)
        elif refit_done and not abl_done: w.update(ablation=2)
        elif abl_done and not refit_done: w.update(refit=2)
        else: w.update(main=2)
    state = (collecting, dead, refit_done, abl_done)
    if state != last: log(f"state collecting={collecting} refit_failed_gate={dead} refit_done={refit_done} ablation_done={abl_done} -> {w}"); last = state
    # supervisors that are needed must be alive; the main one always (it is idle at 0 workers)
    if not alive("main"): start("main")
    if not collecting and not abl_done and not alive("ablation"): start("ablation")
    if started and not finished("refit") and (D / "checkpoint_sha256_refit.json").exists() and not alive("refit"): start("refit")
    for k, n in w.items():
        if OUTS[k].exists(): setw(k, n)
    time.sleep(120)

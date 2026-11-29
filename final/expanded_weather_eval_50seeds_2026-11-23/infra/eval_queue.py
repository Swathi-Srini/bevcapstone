"""Supervisor for the expanded weather evaluation: 4 models x 7 conditions x 50 seeds = 1,400 episodes (started 2026-11-23).

    D:\\bev_Fresh\\bevcapstone\\venv\\Scripts\\python.exe final/expanded_weather_eval_50seeds_2026-11-23/infra/eval_queue.py --workers 1      (run from the repository root; safe to re-run: resumes)

* ONE supervisor at a time (lock file with PID); it launches the ORIGINAL evaluation script once per (model, condition, seed) in its own subprocess, cwd = repository root.
* Worker count is read from control.json every few seconds (edit it to change concurrency without restarting) and is capped by --max-workers and by free RAM.
* A finished episode is written atomically to episodes/<key>.json, then episodes_raw.csv is rebuilt from ALL json files (so a duplicate row is impossible and a crash between the two steps is repaired at the next start).
* A failed attempt is logged (attempts.jsonl, logs/attempts/*.log), retried up to --retries times, then recorded in failed/<key>.json and the queue moves on.  Failures are never counted as results.
* Circuit breaker: 4 consecutive FAST failures (<150 s) stop new launches (infrastructure/systemic problem) instead of burning through the queue.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import psutil

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import summarize as S  # noqa: E402

OUT = C.OUT


def utc(t=None): return datetime.fromtimestamp(t if t else time.time(), timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def jl_append(path, obj):
    with open(path, "a", encoding="utf-8") as f: f.write(json.dumps(obj) + "\n"); f.flush(); os.fsync(f.fileno())


def kill_tree(p):
    try:
        kids = p.children(recursive=True)
    except Exception: kids = []
    for x in kids + [p]:
        try: x.kill()
        except Exception: pass


def acquire_lock():
    lock = OUT / "supervisor.lock"
    if lock.exists():
        try:
            pid = int(lock.read_text().split()[0])
            if pid != os.getpid() and psutil.pid_exists(pid) and "eval_queue" in " ".join(psutil.Process(pid).cmdline()): return False
        except Exception: pass
    lock.write_text(f"{os.getpid()} {utc()}\n"); return True


def kill_orphans():
    """Evaluation subprocesses left over from a crashed supervisor (their cwd work dir is inside OUT/work): their episode would be duplicated, so they are stopped."""
    n = 0
    for p in psutil.process_iter(["pid", "cmdline"]):
        try:
            cl = " ".join(p.info["cmdline"] or [])
            if str(OUT / "work") in cl and p.pid != os.getpid(): kill_tree(p); n += 1
        except Exception: pass
    return n


def read_control(args):
    f = OUT / "control.json"
    if not f.exists(): C.atomic_write(f, json.dumps({"workers": args.workers}))
    try:
        c = json.loads(f.read_text()); args.min_free_gb = float(c.get("min_free_gb", args.min_free_gb))   # RAM gate is adjustable at run time too
        return min(int(c["workers"]), args.max_workers)
    except Exception: return args.workers


def parse_result(model, kind, level, seed, tmp):
    """Return (row dict, trace or None) from the original script's output in tmp, or raise."""
    cond = f"{kind}:{level}"
    if model == "B":
        files = list((tmp / "episodes").glob("*.json"))
        if len(files) != 1: raise RuntimeError(f"expected 1 episode json, found {len(files)}")
        d = json.loads(files[0].read_text()); row = {k: d.get(k) for k in d if k not in ("trace", "weather_check", "info_keys")}; trace = d["trace"]
        wc = d.get("weather_check", {}); row["_weather_module"] = wc.get("module_file")
        # evidence that the weather reached the camera frames (original script records mean |weathered - raw|)
        row["_weather_mean_abs_change_first_sample"] = (wc.get("samples") or [{}])[0].get("mean_abs_change")
    else:
        import csv
        rows = list(csv.DictReader(open(tmp / "episodes.csv", newline="")))
        if len(rows) != 1: raise RuntimeError(f"expected 1 csv row, found {len(rows)}")
        row, trace = rows[0], None
    if str(row["weather"]) != cond or int(row["seed"]) != seed: raise RuntimeError(f"result mismatch: {row.get('weather')} {row.get('seed')} vs {cond} {seed}")
    if row.get("outcome") not in ("success", "crash", "off_road", "timeout"): raise RuntimeError(f"unknown outcome {row.get('outcome')}")
    return row, trace


class Supervisor:
    def __init__(self, a):
        self.a = a; self.running = {}; self.done = set(); self.failed = set(); self.fails = {}; self.fast_fails = 0; self.blocked = False; self.last_launch = 0.0
        self.tasks = C.all_tasks(); self.t0 = None; self.res_hist = []; self.peak_worker_gb = 0.0; self.last_hour = 0; self.last_sample = 0; self.last_prog = 0
        self.state = {}

    # ------------------------------------------------------------------ bookkeeping
    def reconcile(self):
        recs = C.load_records(); self.done = {r["key"] for r in recs}; C.write_raw_csv(recs)
        self.failed = {p.stem for p in (OUT / "failed").glob("*.json")} - self.done
        for p in (OUT / "failed").glob("*.json"):
            if p.stem in self.done: p.unlink()   # a later attempt succeeded
        self.fails = {}
        if (OUT / "attempts.jsonl").exists():
            for line in open(OUT / "attempts.jsonl", encoding="utf-8"):
                try: r = json.loads(line)
                except Exception: continue
                if r["status"] != "ok": self.fails[r["key"]] = self.fails.get(r["key"], 0) + 1
        if self.a.retry_failed:
            for k in list(self.failed): (OUT / "failed" / f"{k}.json").unlink(); self.fails.pop(k, None)
            self.failed = set()
        shutil.rmtree(OUT / "work", ignore_errors=True); (OUT / "work").mkdir(exist_ok=True)

    def pending(self):
        run = set(self.running)
        return [t for t in self.tasks if C.key_of(*t) not in self.done and C.key_of(*t) not in self.failed and C.key_of(*t) not in run]

    # ------------------------------------------------------------------ launching / reaping
    def launch(self, task):
        model, kind, level, seed = task; key = C.key_of(*task); n = self.fails.get(key, 0) + 1
        tmp = OUT / "work" / key; shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir(parents=True)
        log = OUT / "logs" / "attempts" / f"{key}.try{n}.{datetime.now().strftime('%Y%m%dT%H%M%S')}.log"
        fh = open(log, "w", encoding="utf-8", errors="replace")
        env = dict(os.environ, SDL_VIDEODRIVER="dummy", PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
        cmd = C.build_cmd(model, kind, level, seed, tmp)
        p = subprocess.Popen(cmd, cwd=str(C.ROOT), stdout=fh, stderr=subprocess.STDOUT, env=env, creationflags=0x00004000)  # BELOW_NORMAL priority keeps the machine usable
        self.running[key] = dict(p=p, ps=psutil.Process(p.pid), task=task, t0=time.time(), tmp=tmp, log=log, fh=fh, attempt=n, peak_gb=0.0)
        self.last_launch = time.time(); self.say(f"START {key} attempt {n} (workers {len(self.running)})")

    def say(self, msg):
        line = f"[{utc()}] {msg}"; print(line, flush=True)

    def reap(self):
        for key in list(self.running):
            w = self.running[key]; p = w["p"]; rc = p.poll(); el = time.time() - w["t0"]
            try:
                rss = sum(x.memory_info().rss for x in [w["ps"]] + w["ps"].children(recursive=True)) / 2**30; w["peak_gb"] = max(w["peak_gb"], rss)
            except Exception: pass
            if rc is None and el > self.a.episode_timeout_h * 3600:
                kill_tree(w["ps"]); rc = -999; err = f"killed after exceeding the {self.a.episode_timeout_h} h per-episode limit"
            elif rc is None: continue
            else: err = None
            w["fh"].close(); model, kind, level, seed = w["task"]; t1 = time.time(); row = trace = None
            if rc == 0:
                try: row, trace = parse_result(model, kind, level, seed, w["tmp"])
                except Exception as e: err = f"result parse failed: {e!r}"
            elif err is None:
                tail = open(w["log"], encoding="utf-8", errors="replace").read()[-600:].replace("\n", " | "); err = f"exit code {rc}: {tail}"
            status = "ok" if row is not None else "failed"
            jl_append(OUT / "attempts.jsonl", dict(key=key, model=model, weather=kind, severity=level, seed=seed, attempt=w["attempt"], start_utc=utc(w["t0"]), end_utc=utc(t1), runtime_s=round(t1 - w["t0"], 1),
                                                   rc=rc, status=status, error=err, peak_rss_gb=round(w["peak_gb"], 2), log=str(w["log"].relative_to(OUT))))
            if status == "ok":
                rec = dict(key=key, model=model, kind=kind, level=level, seed=seed, start_utc=utc(w["t0"]), end_utc=utc(t1), runtime_s=round(t1 - w["t0"], 1), attempt=w["attempt"], peak_rss_gb=round(w["peak_gb"], 2),
                           row=row, trace=trace, checkpoint=C.MODELS[model]["ckpt"], checkpoint_sha256=C.PINS[C.MODELS[model]["ckpt"]], command=C.build_cmd(model, kind, level, seed, "<work>"))
                C.atomic_write(OUT / "episodes" / f"{key}.json", json.dumps(rec)); self.done.add(key); self.fast_fails = 0
                C.write_raw_csv(C.load_records()); self.say(f"DONE  {key} outcome={row['outcome']} runtime={t1 - w['t0']:.0f}s peak_rss={w['peak_gb']:.1f}GB  [{len(self.done)}/{C.TARGET}]")
                self.write_progress()
            else:
                self.fails[key] = self.fails.get(key, 0) + 1; self.say(f"FAIL  {key} attempt {w['attempt']}: {err[:300]}")
                if t1 - w["t0"] < 150: self.fast_fails += 1
                if self.fast_fails >= 4 and not self.blocked:
                    self.blocked = True; self.say("BLOCKED: 4 consecutive fast failures -> no new launches until investigated"); self.fails[key] -= 1   # not the episode's fault
                elif self.fails[key] >= self.a.retries + 1:
                    C.atomic_write(OUT / "failed" / f"{key}.json", json.dumps(dict(key=key, model=model, weather=kind, severity=level, seed=seed, attempts=self.fails[key], last_error=err, utc=utc()))); self.failed.add(key)
                    self.say(f"GAVE UP {key} after {self.fails[key]} attempts (recorded in failed/, queue continues)")
            shutil.rmtree(w["tmp"], ignore_errors=True); del self.running[key]

    # ------------------------------------------------------------------ monitoring / reporting
    def sample(self):
        vm = psutil.virtual_memory(); worker_gb = 0.0
        for w in self.running.values():
            try: worker_gb += sum(x.memory_info().rss for x in [w["ps"]] + w["ps"].children(recursive=True)) / 2**30
            except Exception: pass
        self.peak_worker_gb = max(self.peak_worker_gb, worker_gb)
        row = dict(utc=utc(), workers=len(self.running), mem_used_gb=round((vm.total - vm.available) / 2**30, 2), mem_avail_gb=round(vm.available / 2**30, 2), cpu_pct=psutil.cpu_percent(interval=None),
                   worker_rss_gb=round(worker_gb, 2), done=len(self.done), failed=len(self.failed))
        f = OUT / "resource_usage.csv"; new = not f.exists()
        with open(f, "a", encoding="utf-8") as fh:
            if new: fh.write(",".join(row) + "\n")
            fh.write(",".join(str(v) for v in row.values()) + "\n")
        self.last_res = row; return row

    def write_progress(self):
        recs = C.load_records(); S.write_progress(recs, self, self.t0)

    def maybe_daily(self):
        el = time.time() - self.t0; day = int(el // 86400)
        for d in range(1, day + 1):
            if not (OUT / "daily_reports" / f"day_{d}.md").exists(): S.write_daily(d, C.load_records(), self, self.t0)

    # ------------------------------------------------------------------ main loop
    def run(self):
        st = OUT / "state.json"
        self.state = json.loads(st.read_text()) if st.exists() else {"start_epoch": time.time(), "start_utc": utc(), "supervisor_starts": []}
        self.state["supervisor_starts"].append(utc()); C.atomic_write(st, json.dumps(self.state)); self.t0 = self.state["start_epoch"]
        self.say(f"supervisor start (pid {os.getpid()}); orphan evaluation processes stopped: {kill_orphans()}")
        self.reconcile(); self.say(f"resume state: done={len(self.done)} failed={len(self.failed)} pending={len(self.pending())}")
        try:
            import ctypes; ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)   # keep the machine awake while running (not persistent)
        except Exception: pass
        psutil.cpu_percent(interval=None)
        while True:
            self.reap(); now = time.time()
            target = read_control(self.a); pend = self.pending()
            if not pend and not self.running: break
            if len(self.running) < target and pend and not self.blocked and now - self.last_launch > self.a.stagger_s:
                avail = psutil.virtual_memory().available / 2**30
                if avail >= self.a.min_free_gb: self.launch(pend[0])
                elif now - getattr(self, "_warned", 0) > 300: self._warned = now; self.say(f"waiting for RAM: available {avail:.1f} GB < {self.a.min_free_gb} GB")
            if now - self.last_sample >= 60:
                self.last_sample = now; self.sample(); self.write_progress(); self.maybe_daily()
                try:
                    import ctypes; ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
                except Exception: pass
            if now - self.last_hour >= 3600:
                self.last_hour = now; self.say(S.one_line(C.load_records(), self))
            time.sleep(5)
        self.sample(); self.write_progress(); self.maybe_daily()
        self.say(f"QUEUE EMPTY: done={len(self.done)} failed={len(self.failed)}; running finalisation")
        S.finalize(self.t0, self)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=1); ap.add_argument("--max-workers", type=int, default=3); ap.add_argument("--min-free-gb", type=float, default=2.0)
    ap.add_argument("--episode-timeout-h", type=float, default=4.0); ap.add_argument("--retries", type=int, default=2); ap.add_argument("--stagger-s", type=int, default=90)
    ap.add_argument("--retry-failed", action="store_true"); a = ap.parse_args()
    os.chdir(C.ROOT)
    if not acquire_lock(): print("another supervisor is already running; exiting"); return
    bad = C.verify_pins()
    if bad: raise SystemExit(f"checkpoint hash mismatch, refusing to run: {bad}")
    try: Supervisor(a).run()
    finally:
        try: (OUT / "supervisor.lock").unlink()
        except Exception: pass


if __name__ == "__main__":
    main()

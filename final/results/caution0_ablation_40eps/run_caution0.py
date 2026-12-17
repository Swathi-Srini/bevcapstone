"""Ablation: Model B (B_refit4) with the policy's caution input FORCED TO 0, on 40 pre-chosen episodes.  Evaluation only.  Plan: PREREGISTRATION.md.

    python final/caution0_ablation_40eps_2026-12-01/run_caution0.py                # run (resumable; one process per episode, as the confirmatory run)
    python final/caution0_ablation_40eps_2026-12-01/run_caution0.py --workers 2    # needs about 8-12 GB free RAM
    python final/caution0_ablation_40eps_2026-12-01/run_caution0.py --analyze      # table and tests from whatever is finished

Identical to run_eval_modelB_refit4_estimator.py except ONE thing: the network receives c = 0.  The estimator still runs and its value is recorded.
"""
import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
B_CKPT = "bev_rl/adaptive/results/camera_dagger_severity/e2e_sevB/best.pt"
EST = "final/estimator_refit_new_weather_2026-11-27/estimator_new_weather_v4.json"
PINS = "final/estimator_refit_new_weather_2026-11-27/checkpoint_sha256_refit4.json"
MAIN = HERE.parent / "modelB_refit4_confirmatory_50seeds_2026-11-27" / "episodes"
CONDS = [("fog", 1.0), ("rain", 1.0)]
SEEDS = list(range(32000, 32020))
HARD_BRAKE = -2.0


def result_path(kind, level, seed):
    return HERE / "episodes" / f"B_c0__{kind}_{level}__s{seed}.json"


def run_one(kind, level, seed):
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    import torch  # noqa: F401  (must precede metadrive on this machine)
    import numpy as np

    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    pins = {p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in (B_CKPT, EST)}
    if json.loads(Path(PINS).read_text()) != pins:
        raise SystemExit("checkpoint / estimator hash differs from the pinned values: refusing to evaluate")
    torch.set_num_threads(2)
    from bev_rl.adaptive import camera_dagger as cd
    from bev_rl.adaptive.env import SCALE
    from bev_rl.adaptive.severity_estimator import SeverityEstimator, predict_frames
    from bev_rl.adaptive.visibility_sensor import features

    class ThresholdEstimator(SeverityEstimator):      # identical to the confirmatory run script
        TAU = 0.5

        def update(self, frame):
            P_, L = predict_frames(self.M, features(frame)[None])
            self.p = P_[0] if self.p is None else (1 - self.ap) * self.p + self.ap * P_[0]
            self.kind_hat = 1 if self.p[1] > self.TAU else (2 if self.p[2] > self.TAU else 0)
            self.c_frame = float(L[0, self.kind_hat]) if self.kind_hat else 0.0
            self.c = self.c_frame if self.c is None else (1 - self.ac) * self.c + self.ac * self.c_frame
            return float(self.c)

    from final.code import pipeline as P
    import bev_policy.runtime as RT
    orig = RT.make_env
    RT.make_env = lambda **kw: orig(**{**kw, "num_scenarios": 40000})
    net, mu, sd = cd.load_net(B_CKPT, True, torch)
    env = P.make_pipeline_env(0.05, 1600, 77)
    env.sensor = ThresholdEstimator(Path(EST))
    env.c_hat = 0.0
    t0 = time.time()
    o, _ = env.reset(options={"scenario_seed": seed, "weather": (kind, level)})
    env.drng = np.random.default_rng(seed * 7 + 1)
    env.sensor.reset()
    env.c_hat = 0.0
    speed, throttle, steer, c_hat = [], [], [], []
    while True:
        bev = env.student_bev()
        raw = (o[:6] * SCALE).astype(np.float32)
        act = cd.student_act(net, True, torch, bev, raw, 0.0, mu, sd)      # THE ABLATION: caution forced to 0
        speed.append(float(env.md.agent.speed))
        c_hat.append(float(env.c_hat))
        steer.append(float(act[0]))
        throttle.append(float(act[1]))
        o, _, te, tr, info = env.step(act)
        if te or tr:
            break
    sp = np.asarray(speed, float)
    dec = np.diff(sp) / 0.1 if len(sp) > 1 else np.zeros(0)
    hb = dec < HARD_BRAKE
    row = {"model": "B_c0", "weather": f"{kind}:{level}", "seed": seed, "outcome": info["outcome"], "steps": int(info["steps"]), "duration_s": info["steps"] * 0.1,
           "route_completion": float(info["route_completion"]), "energy_wh": float(info["energy_wh"]), "distance_m": float(info["distance_m"]),
           "wh_per_km": float(info["energy_wh"] / max(info["distance_m"] / 1000.0, 1e-3)), "mean_speed": float(info["mean_speed"]), "max_speed": float(sp.max()),
           "hard_brake_events": int(np.sum(hb & ~np.r_[False, hb[:-1]])) if len(hb) else 0, "c_fed_to_policy": 0.0,
           "mean_c_hat_not_used": float(np.mean(c_hat)), "wall_s": round(time.time() - t0)}
    res = result_path(kind, level, seed)
    tmp = res.with_suffix(".tmp")
    tmp.write_text(json.dumps({"kind": kind, "level": level, "seed": seed, "row": row, "trace": {"speed": speed, "throttle": throttle, "steer": steer, "c_hat": c_hat}}))
    tmp.replace(res)
    env.md.close()
    print(json.dumps(row), flush=True)


def run_all(workers):
    (HERE / "episodes").mkdir(parents=True, exist_ok=True)
    (HERE / "logs").mkdir(exist_ok=True)
    todo = [(k, l, s) for s in SEEDS for k, l in CONDS if not result_path(k, l, s).exists()]     # seed-major
    print(f"{len(todo)} of {len(SEEDS) * len(CONDS)} episodes to run, workers {workers}", flush=True)

    def launch(job):
        k, l, s = job
        log = HERE / "logs" / f"{k}_{l}_s{s}.log"
        t0 = time.time()
        with open(log, "w") as fh:
            rc = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--one", k, str(l), str(s)], stdout=fh, stderr=subprocess.STDOUT).returncode
        ok = result_path(k, l, s).exists()
        outcome = json.loads(result_path(k, l, s).read_text())["row"]["outcome"] if ok else f"FAILED rc={rc}, see {log}"
        print(f"{time.strftime('%H:%M')} {k} {l} s{s}: {outcome} ({(time.time() - t0) / 60:.0f} min)", flush=True)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(launch, todo))
    print("DONE", flush=True)


def analyze():
    from scipy.stats import wilcoxon

    def load(path):
        return json.loads(path.read_text())["row"] if path.exists() else None

    mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")
    out = ["# Caution forced to 0 against estimated caution (same policy, same seeds)", "",
           "| Condition | Pairs | Arm | Success | Crash | Timeout | Max speed | Mean speed | Wh/km | Hard brakes per km |", "|---|---|---|---|---|---|---|---|---|---|"]
    tests = []
    for k, l in CONDS:
        seeds, A = [], {"clear (estimated c)": [], f"{k} (estimated c)": [], f"{k} (c = 0)": []}
        for s in SEEDS:
            trio = (load(MAIN / f"B_refit4__clear_0.0__s{s}.json"), load(MAIN / f"B_refit4__{k}_{l}__s{s}.json"), load(result_path(k, l, s)))
            if all(trio):
                seeds.append(s)
                for arm, r in zip(A, trio):
                    A[arm].append(r)
        if not seeds:
            continue
        for arm, R in A.items():
            n = len(R)
            cnt = lambda o: sum(r["outcome"] == o for r in R)
            out.append(f"| {k} {l} | {n} | {arm} | {cnt('success')}/{n} | {cnt('crash')}/{n} | {cnt('timeout')}/{n} | {mean([float(r['max_speed']) for r in R]):.2f} | "
                       f"{mean([float(r['mean_speed']) for r in R]):.2f} | {mean([float(r['wh_per_km']) for r in R]):.1f} | "
                       f"{mean([float(r['hard_brake_events']) / max(float(r['distance_m']) / 1000, 1e-3) for r in R]):.1f} |")
        clear, est, c0 = ([float(r["max_speed"]) for r in R] for R in A.values())
        diff = [a - b for a, b in zip(c0, est)]
        p = wilcoxon(c0, est).pvalue if any(diff) else 1.0
        removed = (mean(c0) - mean(est)) / (mean(clear) - mean(est)) if mean(clear) != mean(est) else float("nan")
        tests.append((f"{k} {l}", len(seeds), mean(diff), p, removed))
    out += ["", "## Primary test: max speed, c = 0 against estimated c (paired Wilcoxon, Holm over the 2 conditions)", "",
            "| Condition | Pairs | Max speed difference (m/s) | p | Holm p | Share of the clear-to-weather reduction that disappears with c = 0 |", "|---|---|---|---|---|---|"]
    running = 0.0
    holm = {}
    for i, t in enumerate(sorted(tests, key=lambda t: t[3])):
        running = max(running, min(1.0, (len(tests) - i) * t[3]))
        holm[t[0]] = running
    for name, n, d, p, removed in tests:
        out.append(f"| {name} | {n} | {d:+.2f} | {p:.1e} | {holm[name]:.1e} | {'n/a' if math.isnan(removed) else f'{100 * removed:.0f}%'} |")
    done = sum(result_path(k, l, s).exists() for s in SEEDS for k, l in CONDS)
    out += ["", f"Episodes finished: {done} of {len(SEEDS) * len(CONDS)}." + ("" if done == len(SEEDS) * len(CONDS) else " INCOMPLETE: do not report yet.")]
    (HERE / "results_ablation.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=1, choices=[1, 2])
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--one", nargs=3)
    a = ap.parse_args()
    if a.one:
        run_one(a.one[0], float(a.one[1]), int(a.one[2]))
    elif a.analyze:
        analyze()
    else:
        run_all(a.workers)


if __name__ == "__main__":
    main()

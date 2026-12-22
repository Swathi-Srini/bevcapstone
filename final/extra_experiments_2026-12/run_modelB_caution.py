"""DAgger Model B (B_refit4) with the policy's caution input overridden.  Evaluation only.

Runs the paper's evaluator (run_eval_modelB_refit4_estimator.py) unchanged, except that the value handed to
cd.student_act is replaced:  --mode fixed05 -> c = 0.5 ;  --mode oracle -> c = true weather level ;
--mode estimated -> not replaced (reproduction check).  The estimator still runs, so mean_c_hat in the CSV is the
ESTIMATOR's value, not the value the policy received.  Images are weather-degraded in every mode.

One process per episode (as in the confirmatory run).  Restartable: finished seeds are skipped.

    venv/Scripts/python.exe final/extra_experiments_2026-12/run_modelB_caution.py --mode fixed05 --conds "clear:0.0;fog:0.3"
"""
import argparse
import importlib.util
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone

from common_extra import CONDS, ROOT, OUTPUTS, rebuild_csv

EVAL = ROOT / "final" / "estimator_refit_new_weather_2026-11-27" / "run_eval_modelB_refit4_estimator.py"
LABEL = {"fixed05": "B_fixedc05", "oracle": "B_oracle", "estimated": "B_refit4"}


def folder_for(mode, kind, level):
    cond = "clear" if kind == "clear" else f"{kind}_{level}"
    return OUTPUTS / {"fixed05": f"fixedc05_{cond}", "oracle": f"oracle_{cond}", "estimated": f"repro_{cond}"}[mode]


def child(mode, kind, level, seed, work):
    import os
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    spec = importlib.util.spec_from_file_location("refit4_eval", EVAL)
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)          # imports torch before metadrive, as the original does
    from bev_rl.adaptive import camera_dagger as cd
    original = cd.student_act
    if mode != "estimated":
        forced = 0.5 if mode == "fixed05" else (0.0 if kind == "clear" else float(level))
        cd.student_act = lambda net, uses_c, torch, bev, raw, c, mu, sd: original(net, uses_c, torch, bev, raw, forced, mu, sd)
    sys.argv = [str(EVAL), "--model", "B", "--seeds", f"{seed}-{seed}", "--conds", f"{kind}:{level}", "--out", work,
                "--density", "0.05", "--horizon", "1600"]
    ev.main()


def now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=list(LABEL), required=True)
    ap.add_argument("--conds", default=";".join(f"{k}:{l}" for k, l in CONDS))
    ap.add_argument("--seeds", default="32000-32049")
    ap.add_argument("--child", nargs=4, metavar=("KIND", "LEVEL", "SEED", "WORK"))
    a = ap.parse_args()
    if a.child:
        k, l, s, work = a.child
        return child(a.mode, k, float(l), int(s), work)
    lo, hi = (a.seeds.split("-") + [a.seeds])[:2]
    conds = [(c.split(":")[0], float(c.split(":")[1])) for c in a.conds.split(";")]
    for seed in range(int(lo), int(hi) + 1):          # seed-major: an interrupted run stays paired across conditions
        for kind, level in conds:
            out = folder_for(a.mode, kind, level)
            key = f"{LABEL[a.mode]}__{kind}_{level}__s{seed}"
            done = out / "records" / f"{key}.json"
            if done.exists():
                continue
            work = out / "work" / key
            shutil.rmtree(work, ignore_errors=True)   # a half-finished attempt leaves a claim that would block the rerun
            work.mkdir(parents=True)
            done.parent.mkdir(exist_ok=True)
            start, t0 = now(), time.time()
            with (work / "run.log").open("w") as log:
                rc = subprocess.call([sys.executable, "-u", __file__, "--mode", a.mode, "--child", kind, str(level), str(seed), str(work)],
                                     stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
            res = list((work / "episodes").glob("*.json"))
            if rc != 0 or not res:
                print(f"{now()} FAILED {key} exit={rc}; see {work / 'run.log'}", flush=True)
                continue
            row = json.loads(res[0].read_text())
            row.pop("trace", None)
            row.pop("weather_check", None)
            rec = dict(model=LABEL[a.mode], kind=kind, level=level, seed=seed, key=key, start_utc=start, end_utc=now(),
                       runtime_s=round(time.time() - t0, 1), attempt=1, row=row)
            done.write_text(json.dumps(rec))
            shutil.rmtree(work)
            n = rebuild_csv(out)
            print(f"{now()} {key}: {row['outcome']} steps={row['steps']} rc={row['route_completion']:.4f} "
                  f"v={row['mean_speed']:.3f} wh/km={row['wh_per_km']:.3f} ({rec['runtime_s']:.0f} s, {n} done)", flush=True)


if __name__ == "__main__":
    main()

"""New PPO checkpoint (ppo_from_modelB_dagger_v4_rs001) evaluated INSIDE the DAgger evaluator.  Evaluation only.

The paper's evaluator (final/estimator_refit_new_weather_2026-11-27/run_eval_modelB_refit4_estimator.py) runs
unchanged: same environment, weather-noise stream, perception, v4 caution estimator, scoring and energy.  The only
difference is the function that turns (BEV, scalar state, caution) into an action: cd.student_act is replaced by
the PPO policy's deterministic action.  The PPO net is NOT the DAgger BEVScalarPolicy class (it is an SB3
MultiInputPolicy with DaggerFusionFeatures), but its inputs are identical:
    bev (1,64,64) | scalar ((raw - mean) / std) * KEEP (6) | caution (1) = the estimated c  ->  action (2) in [-1, 1]
Those input conventions are asserted at start-up against bev_policy/dagger_ppo.py.

Caveat: PPO was trained in the dagger_ppo.py environment (other weather-noise stream / perception settings), so it
runs slightly outside its training conditions here, while DAgger is native to this harness.

One process per episode, restartable (finished seeds are skipped).  Output: bev_policy/outputs/ppo_in_daggerharness_<condition>/

    venv/Scripts/python.exe final/extra_experiments_2026-12/run_ppo_in_dagger_harness.py --conds "clear:0.0;rain:0.3"
"""
import argparse
import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone

from common_extra import ROOT, OUTPUTS, rebuild_csv

EVAL = ROOT / "final" / "estimator_refit_new_weather_2026-11-27" / "run_eval_modelB_refit4_estimator.py"
PPO_CKPT = ROOT / "bev_policy" / "checkpoints" / "ppo_from_modelB_dagger_v4_rs001.zip"
PPO_SHA = "226ac082aac647ceae46f1738033448282f42ade28a624718e68213228bb752d"   # as recorded in every ppo_v4_rs001 manifest
LABEL = "B_ppo_rs001"


def folder_for(kind, level):
    return OUTPUTS / f"ppo_in_daggerharness_{'clear' if kind == 'clear' else f'{kind}_{level}'}"


def now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def child(kind, level, seed, work):
    import os
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    spec = importlib.util.spec_from_file_location("refit4_eval", EVAL)
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)               # imports torch before metadrive, as the original does
    import numpy as np
    import torch
    from bev_rl.adaptive import camera_dagger as cd
    from bev_rl.adaptive.caution import KEEP
    import bev_policy.dagger_ppo as dp

    sha = hashlib.sha256(PPO_CKPT.read_bytes()).hexdigest()
    if sha != PPO_SHA:
        raise SystemExit(f"PPO checkpoint hash differs from the evaluated one: {sha}")
    # the PPO policy must receive exactly what dagger_ppo.py gave it during training / evaluation
    saved = torch.load(ev.B_CKPT, map_location="cpu", weights_only=True)
    _, mean, std, _ = dp._load_dagger(ROOT / ev.B_CKPT)
    assert np.array_equal(np.asarray(dp.KEEP_SCALARS), np.asarray(KEEP)), "scalar mask differs"
    assert np.array_equal(mean, np.asarray(saved["scalar_mean"], np.float32)), "scalar mean differs"
    assert np.array_equal(std, np.asarray(saved["scalar_std"], np.float32)), "scalar std differs (clipped in dagger_ppo)"
    model = dp._load_ppo_checkpoint(PPO_CKPT, "cpu")
    assert tuple(model.observation_space["bev"].shape) == (1, 64, 64)
    assert tuple(model.observation_space["scalar"].shape) == (6,) and tuple(model.observation_space["caution"].shape) == (1,)
    torch.set_num_threads(2)

    def ppo_act(net, uses_c, torch_, bev, raw, c, mu, sd):
        obs = {"bev": np.asarray(bev, np.float32)[None],
               "scalar": (((raw - mu) / sd) * KEEP).astype(np.float32),
               "caution": np.array([float(np.clip(c, 0.0, 1.0))], np.float32)}
        action, _ = model.predict(obs, deterministic=True)
        return np.asarray(action, np.float32).reshape(-1)[:2]

    cd.student_act = ppo_act
    sys.argv = [str(EVAL), "--model", "B", "--seeds", f"{seed}-{seed}", "--conds", f"{kind}:{level}", "--out", work,
                "--density", "0.05", "--horizon", "1600"]
    ev.main()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conds", default="clear:0.0;rain:0.3")
    ap.add_argument("--seeds", default="32000-32049")
    ap.add_argument("--child", nargs=4, metavar=("KIND", "LEVEL", "SEED", "WORK"))
    a = ap.parse_args()
    if a.child:
        k, l, s, work = a.child
        return child(k, float(l), int(s), work)
    lo, hi = (a.seeds.split("-") + [a.seeds])[:2]
    conds = [(c.split(":")[0], float(c.split(":")[1])) for c in a.conds.split(";")]
    for kind, level in conds:                          # condition by condition: clear first, then rain 0.3
        for seed in range(int(lo), int(hi) + 1):
            out = folder_for(kind, level)
            key = f"{LABEL}__{kind}_{level}__s{seed}"
            done = out / "records" / f"{key}.json"
            if done.exists():
                continue
            work = out / "work" / key
            shutil.rmtree(work, ignore_errors=True)    # a half-finished attempt leaves a claim that would block the rerun
            work.mkdir(parents=True)
            done.parent.mkdir(exist_ok=True)
            start, t0 = now(), time.time()
            with (work / "run.log").open("w") as log:
                rc = subprocess.call([sys.executable, "-u", __file__, "--child", kind, str(level), str(seed), str(work)],
                                     stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
            res = list((work / "episodes").glob("*.json"))
            if rc != 0 or not res:
                print(f"{now()} FAILED {key} exit={rc}; see {work / 'run.log'}", flush=True)
                continue
            row = json.loads(res[0].read_text())
            row.pop("trace", None)
            row.pop("weather_check", None)
            rec = dict(model=LABEL, kind=kind, level=level, seed=seed, key=key, start_utc=start, end_utc=now(),
                       runtime_s=round(time.time() - t0, 1), attempt=1, row=row)
            done.write_text(json.dumps(rec))
            shutil.rmtree(work)
            n = rebuild_csv(out)
            print(f"{now()} {key}: {row['outcome']} steps={row['steps']} rc={row['route_completion']:.4f} "
                  f"v={row['mean_speed']:.3f} wh/km={row['wh_per_km']:.3f} ({rec['runtime_s']:.0f} s, {n} done)", flush=True)


if __name__ == "__main__":
    main()

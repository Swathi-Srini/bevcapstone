"""Collect estimator features under the CURRENT weather module (see PREREGISTRATION.md).  Data collection only: nothing is trained; no existing file is modified.

    D:\\bev_Fresh\\bevcapstone\\venv\\Scripts\\python.exe final/estimator_refit_new_weather_2026-11-27/collect_features.py --seeds 8100-8123 --stride 5 --out final/estimator_refit_new_weather_2026-11-27/features_fit
(run from the repository root; resumable: a finished seed file is never recomputed)

A clear MetaDrive episode is driven by the IDM agent (density 0.05, horizon 600).  After step t (t % stride == 0, t >= stride) the raw front-left frame is taken ONCE and replayed through all 11 conditions with the live weather call:
np.random.seed(20261114 + global_seed*100003 + t); apply_weather(left, kind, level)  == the front-left output of final.code.pipeline.weather_frames (checked on the first frame below).  features() = visibility_sensor.features.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
import torch  # noqa: F401  (must precede metadrive on this machine)
import numpy as np

sys.path.insert(0, ".")
CONDS = [("clear", 0.0), ("fog", 0.3), ("fog", 0.45), ("fog", 0.6), ("fog", 0.8), ("fog", 1.0), ("rain", 0.2), ("rain", 0.3), ("rain", 0.45), ("rain", 0.6), ("rain", 1.0)]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seeds", required=True); ap.add_argument("--stride", type=int, required=True); ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--horizon", type=int, default=600); ap.add_argument("--density", type=float, default=0.05); a = ap.parse_args()
    lo, hi = a.seeds.split("-"); seeds = range(int(lo), int(hi) + 1); a.out.mkdir(parents=True, exist_ok=True); torch.set_num_threads(2)
    from bev_policy.runtime import make_env
    from bev_state import BEVStateAssembler
    from manual_drive_stereo_yolo_weather import CAMERA_RIGS, frame_from_sensor  # noqa: F401
    from final.code import fast_weather, pipeline as P
    from weather.weather_utils import apply_weather
    from bev_rl.adaptive.visibility_sensor import features
    fast_weather.install()
    env = make_env(use_idm=True, render=False, traffic_density=a.density, horizon=a.horizon, num_scenarios=10000); asm = BEVStateAssembler(); checked = False
    for seed in seeds:
        f = a.out / f"s{seed}.npz"
        if f.exists(): continue
        t0 = time.time(); env.reset(seed=seed); asm.mount_if_needed(env); gseed = int(env.engine.global_seed); T, F = [], []; t = 0
        while True:
            _, _, te, tr, info = env.step([0.0, 0.0]); t += 1
            if t % a.stride == 0:
                left = frame_from_sensor(env, "front_left_camera"); ns = 20261114 + gseed * 100003 + t; row = []
                for kind, level in CONDS:
                    if kind == "clear": img = left
                    else: np.random.seed(ns); img = apply_weather(left, kind, level)
                    row.append(features(img))
                if not checked:   # equivalence with the live pipeline function, on the first frame (needs the right frame too)
                    raw = {n: frame_from_sensor(env, n) for n in CAMERA_RIGS}
                    for kind, level in [("fog", 0.6), ("rain", 0.6)]:
                        live = P.weather_frames(raw, kind, level, ns)["front_left_camera"]; np.random.seed(ns); mine = apply_weather(raw["front_left_camera"], kind, level)
                        assert np.array_equal(live, mine), f"front-left output differs from the live pipeline for {kind} {level}"
                    checked = True; print("equivalence with final.code.pipeline.weather_frames: OK (fog 0.6, rain 0.6)", flush=True)
                T.append(t); F.append(row)
            if te or tr or t >= a.horizon: break
        tmp = a.out / f"s{seed}.tmp.npz"; np.savez(tmp, t=np.array(T), feat=np.array(F), cond_names=np.array([f"{k}:{l}" for k, l in CONDS]), seed=seed, global_seed=gseed, stride=a.stride, steps=t, outcome=str(info.get("arrive_dest")))
        os.replace(tmp, f); print(json.dumps(dict(seed=seed, frames=len(T), steps=t, wall_s=round(time.time() - t0))), flush=True)
    env.close()


if __name__ == "__main__":
    main()

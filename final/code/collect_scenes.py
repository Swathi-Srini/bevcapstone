"""Collect raw clear-weather camera frames + privileged object truth from IDM-driven scenes (NEW 2026-11-19).  No policy, no weather, no perception: simulator + camera rig only.

    python final/code/collect_scenes.py --seeds 7000-7003 --out final/data/scenes --worker 1

Purpose: (a) training / validation frames for the visibility estimator (front-left camera; weather is applied OFFLINE with the real weather function), (b) full 5-camera frames + truth object lists for measuring the effect of
pipeline simplifications (stereo scale, camera subsets, YOLO size) against simulator truth.  IDM drives the ego (density 0.05, the study density) so scenes contain realistic route views and traffic.
Every ENVERY frames the front-left raw frame is saved; every FULL_EVERY-th of those also saves all five raw cameras and the truth objects in the ego frame (x right, y forward; the BEV window).
Resumable: a scene whose done.json exists is skipped.  Seed ranges are disjoint from every evaluation / historical-training seed (see final/configs/seeds.json).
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
import cv2

sys.path.insert(0, ".")
import bev_policy  # noqa: F401
from bev_policy.runtime import make_env
from manual_drive_stereo_yolo_weather import CAMERA_RIGS, frame_from_sensor, mount_camera_rig

EVERY, FULL_EVERY, HORIZON, DENSITY = 25, 4, 700, 0.05


def truth_objects(md):
    ag = md.agent; ego, th = np.asarray(ag.position, float), float(ag.heading_theta)
    right, fwd = np.array([np.sin(th), -np.cos(th)]), np.array([np.cos(th), np.sin(th)]); out = []
    for o in md.engine.get_objects(lambda o: hasattr(o, "speed")).values():
        if o is ag: continue
        d = np.asarray(o.position, float) - ego; x, y = float(d @ right), float(d @ fwd)
        if -10.0 <= x <= 10.0 and -2.5 <= y <= 17.5: out.append({"x": x, "y": y, "w": float(getattr(o, "WIDTH", 1.85)), "l": float(getattr(o, "LENGTH", 4.5))})
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seeds", required=True); ap.add_argument("--out", type=Path, required=True); ap.add_argument("--worker", type=int, default=1); a = ap.parse_args()
    lo, hi = (a.seeds.split("-") + [a.seeds])[:2]; seeds = list(range(int(lo), int(hi) + 1))
    md = make_env(use_idm=True, render=False, traffic_density=DENSITY, horizon=HORIZON)
    for s in seeds:
        d = a.out / f"s{s}"
        if (d / "done.json").exists(): continue
        d.mkdir(parents=True, exist_ok=True); t0 = time.time(); md.reset(seed=s); mount_camera_rig(md); n_saved = 0; k = 0; info = {}
        for step in range(1, HORIZON + 1):
            _, _, te, tr, info = md.step(np.zeros(2, np.float32))
            if step % EVERY == 0:
                cv2.imwrite(str(d / f"fl_t{step:04d}.png"), frame_from_sensor(md, "front_left_camera")); n_saved += 1
                if k % FULL_EVERY == 0:
                    for n in CAMERA_RIGS:
                        if n != "front_left_camera": cv2.imwrite(str(d / f"{n}_t{step:04d}.png"), frame_from_sensor(md, n))
                    (d / f"truth_t{step:04d}.json").write_text(json.dumps({"objects": truth_objects(md), "speed": float(md.agent.speed)}))
                k += 1
            if te or tr: break
        (d / "done.json").write_text(json.dumps({"seed": s, "steps": step, "frames": n_saved, "arrive_dest": bool(info.get("arrive_dest")), "wall_s": round(time.time() - t0)})); print(s, step, n_saved, round(time.time() - t0), flush=True)
    md.close()


if __name__ == "__main__":
    main()

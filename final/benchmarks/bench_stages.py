"""Per-stage timing of the camera -> weather -> stereo -> YOLO -> BEV pipeline (NEW, 2026-11-19).  Pilot measurement only: no policy, no training, no evaluation.

    python final/benchmarks/bench_stages.py --steps 20 --out final/benchmarks/bench_stages.json

Drives the UPDATED repository's pipeline components (bev_policy.runtime / perception, bev_state.assembler) with a constant gentle action and times every stage.  It also records the front-stereo valid-depth
fraction per (weather, stereo scale) so the earlier suspicion "front stereo is almost empty at scale 0.5" is measured on the exact code path.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
import torch  # noqa: F401  (import before metadrive: avoids a DLL load-order failure on this machine)
import numpy as np

sys.path.insert(0, ".")
import bev_policy  # noqa: F401  (adds 'YOLO+weather module' to sys.path)
from bev_policy.runtime import make_env
from bev_policy.perception import run_perception
from bev_state.assembler import BEVStateAssembler
from manual_drive_stereo_yolo_weather import CAMERA_RIGS, frame_from_sensor
from yolo.yolo_utils import ensure_yolo_model


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--steps", type=int, default=20); ap.add_argument("--density", type=float, default=0.05); ap.add_argument("--seed", type=int, default=5200); ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    yolo = ensure_yolo_model("cpu", "weights/yolov8n.pt", None, 0.25)
    sim = make_env(use_idm=False, render=False, traffic_density=a.density, horizon=1600)
    asm = BEVStateAssembler()
    t0 = time.perf_counter(); _, info = sim.reset(seed=a.seed); asm.mount_if_needed(sim); init_s = time.perf_counter() - t0
    rng = np.random.default_rng(1)
    T = {k: [] for k in ["sim_step", "capture", "weather+stereo+yolo(total)", "assemble_bev"]}
    configs = [("clear", 0.0, 1.0, 640), ("clear", 0.0, 0.5, 320), ("fog", 0.75, 1.0, 640), ("fog", 0.75, 0.5, 320), ("rain", 0.75, 1.0, 640), ("rain", 0.75, 0.5, 320)]
    res = {"init_seconds": init_s, "steps": a.steps, "density": a.density, "seed": a.seed, "configs": {}}
    for weather, lvl, scale, isz in configs:
        yolo.inference_size = isz; valid, ts, tc, tp, tb, nbox, nbev = [], [], [], [], [], [], []
        for i in range(a.steps):
            t = time.perf_counter(); _, _, term, trunc, info = sim.step(np.array([0.0, 0.25], np.float32)); ts.append(time.perf_counter() - t)
            t = time.perf_counter(); frames = {n: frame_from_sensor(sim, n) for n in CAMERA_RIGS}; tc.append(time.perf_counter() - t)
            t = time.perf_counter(); cond, dets, hor, depth = run_perception(frames, yolo, weather, lvl, rng, stereo_matcher=asm.matcher, stereo_scale=scale, return_depth=True); tp.append(time.perf_counter() - t)
            t = time.perf_counter(); st = asm.assemble(env=sim, info=info, detections_by_camera=dets, frames=cond, visibility_range_m=hor, front_depth_map=depth); tb.append(time.perf_counter() - t)
            valid.append(float((depth > 0).mean())); nbox.append(sum(len(v) for v in dets.values())); nbev.append(int((st.bev_grid >= 0.99).sum()))
            if term or trunc: break
        res["configs"][f"{weather}_{lvl}_stereo{scale}_yolo{isz}"] = {"visibility_horizon_m": hor, "n_steps": len(ts), "sim_step_s": float(np.mean(ts)), "capture_s": float(np.mean(tc)), "perception_s": float(np.mean(tp)),
                                                                      "assemble_bev_s": float(np.mean(tb)), "total_s_per_step": float(np.mean(ts) + np.mean(tc) + np.mean(tp) + np.mean(tb)),
                                                                      "front_depth_valid_fraction_mean": float(np.mean(valid)), "front_depth_valid_fraction_median": float(np.median(valid)), "yolo_boxes_per_step": float(np.mean(nbox)), "bev_obstacle_cells_mean": float(np.mean(nbev))}
        print(weather, lvl, "stereo", scale, "yolo", isz, json.dumps(res["configs"][f"{weather}_{lvl}_stereo{scale}_yolo{isz}"]), flush=True)
    a.out.write_text(json.dumps(res, indent=1)); sim.close()


if __name__ == "__main__":
    main()

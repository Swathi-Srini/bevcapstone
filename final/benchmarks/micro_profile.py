"""Micro-profile of the perception stages on REAL captured frames (no simulator; NEW 2026-11-19).  Frames: final/benchmarks/frames_seed5219_step195 (copied from the approved capture; raw 1200x900 BGR).

    python final/benchmarks/micro_profile.py --out final/benchmarks/micro_profile.json

Measures (median of N repeats): the weather function per image (fog/rain, 0.5 and 1.0), YOLOv8n sequential vs batched (conf 0.4 as in bev_rl/adaptive/e2e_pipeline.py), SGBM stereo at scale 1.0/0.75/0.5, and checks that
the batched YOLO returns the same detections as the sequential loop.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
import torch  # noqa: F401
import numpy as np
import cv2

sys.path.insert(0, ".")
import bev_policy  # noqa: F401
import bev_state.assembler as A
from weather.weather_utils import apply_weather
from manual_drive_stereo_yolo_weather import apply_synchronized_stereo_weather, front_stereo_depth
from yolo.yolo_utils import ensure_yolo_model, run_yolo_batch

D = Path("final/benchmarks/frames_seed5219_step195")
NAMES = ["front_left_camera", "front_right_camera", "left_camera", "right_camera", "rear_camera"]


def med(f, n=5):
    ts = []
    for _ in range(n):
        t = time.perf_counter(); f(); ts.append(time.perf_counter() - t)
    return float(np.median(ts))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", type=Path, required=True); ap.add_argument("--repeats", type=int, default=5); a = ap.parse_args()
    raw = {n: cv2.imread(str(D / f"cam_{n}.png")) for n in NAMES}; r = {}
    f0 = raw["front_left_camera"]
    for kind, lvl in [("fog", 0.5), ("fog", 1.0), ("rain", 0.5), ("rain", 1.0)]:
        r[f"weather_{kind}_{lvl}_per_image_s"] = med(lambda: apply_weather(f0, kind, lvl), a.repeats)
        r[f"weather_sync_stereo_pair_{kind}_{lvl}_s"] = med(lambda: apply_synchronized_stereo_weather(raw["front_left_camera"], raw["front_right_camera"], kind, lvl), a.repeats)
    yolo = ensure_yolo_model("cpu", "weights/yolov8n.pt", None, 0.4)
    for isz in (640, 480, 320):
        yolo.inference_size = isz
        views = [raw[n] for n in ["front_left_camera", "left_camera", "right_camera", "rear_camera"]]
        r[f"yolo_sequential_4views_imgsz{isz}_s"] = med(lambda: [A.run_yolo(yolo, v) for v in views], a.repeats)
        r[f"yolo_batched_4views_imgsz{isz}_s"] = med(lambda: run_yolo_batch(yolo, views), a.repeats)
    yolo.inference_size = 640; views = [raw[n] for n in ["front_left_camera", "left_camera", "right_camera", "rear_camera"]]
    seq = [A.run_yolo(yolo, v) for v in views]; bat = run_yolo_batch(yolo, views)
    r["yolo_batch_equals_sequential_640"] = bool(json.dumps(seq, sort_keys=True) == json.dumps(bat, sort_keys=True))
    r["yolo_boxes_sequential_vs_batched_640"] = [sum(len(x) for x in seq), sum(len(x) for x in bat)]
    m = A.BEVStateAssembler().matcher
    for sc in (1.0, 0.75, 0.5):
        r[f"stereo_scale{sc}_s"] = med(lambda: front_stereo_depth(raw["front_left_camera"], raw["front_right_camera"], m, scale=sc), 3)
        d = front_stereo_depth(raw["front_left_camera"], raw["front_right_camera"], m, scale=sc); r[f"stereo_scale{sc}_valid_frac"] = float((d > 0).mean())
    a.out.write_text(json.dumps(r, indent=1)); print(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()

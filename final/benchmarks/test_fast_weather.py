import os, sys, time, json
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
import torch  # noqa
import numpy as np, cv2
sys.path.insert(0, "."); import bev_policy  # noqa
import weather.weather_utils as W
from final.code import fast_weather as F
fr = {n: cv2.imread(f"final/benchmarks/frames_seed5219_step195/cam_{n}.png") for n in ["front_left_camera", "left_camera", "rear_camera"]}
F.install(); res = {}
for n, im in fr.items(): res[n] = F.verify(im)
def t(f, k=5):
    ts = []
    for _ in range(k):
        s = time.perf_counter(); f(); ts.append(time.perf_counter() - s)
    return float(np.median(ts))
im = fr["front_left_camera"]; sp = {}
for kind, lvl in [("fog", 1.0), ("rain", 1.0)]:
    up = W._upstream_atmospheric_attenuation; fast = W._atmospheric_attenuation
    W._atmospheric_attenuation = up; a = t(lambda: W.apply_weather(im, kind, lvl)); W._atmospheric_attenuation = fast; b = t(lambda: W.apply_weather(im, kind, lvl)); sp[f"{kind}_{lvl}"] = {"upstream_s": a, "fast_s": b}
res["timing_per_image"] = sp; print(json.dumps(res, indent=1)); open("final/benchmarks/fast_weather_check.json", "w").write(json.dumps(res, indent=1))

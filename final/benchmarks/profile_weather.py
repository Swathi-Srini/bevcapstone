import os, sys, cProfile, pstats, io
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
import torch  # noqa
import numpy as np, cv2
sys.path.insert(0, "."); import bev_policy  # noqa
from weather.weather_utils import apply_weather
im = cv2.imread("final/benchmarks/frames_seed5219_step195/cam_front_left_camera.png")
for kind, lvl in [("fog", 1.0), ("rain", 1.0)]:
    pr = cProfile.Profile(); np.random.seed(1); pr.enable()
    for _ in range(5): apply_weather(im, kind, lvl)
    pr.disable(); s = io.StringIO(); pstats.Stats(pr, stream=s).sort_stats("tottime").print_stats(7); print(kind, "\n", "\n".join(s.getvalue().splitlines()[3:16]))

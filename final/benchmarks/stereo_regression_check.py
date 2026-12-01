"""Is the valid-depth drop caused by the upstream change to front_stereo_depth?  (NEW 2026-11-19)  Re-implements the OLD post-processing (3355b2d) beside the NEW function on the same real frames."""
import os, sys, json
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
import torch  # noqa
import numpy as np, cv2
sys.path.insert(0, ".")
import bev_policy  # noqa
import bev_state.assembler as A
import manual_drive_stereo_yolo_weather as M
D = "final/benchmarks/frames_seed5219_step195/"
L = cv2.imread(D + "cam_front_left_camera.png"); R = cv2.imread(D + "cam_front_right_camera.png"); m = A.BEVStateAssembler().matcher
out = {"matcher_speckleRange": m.getSpeckleRange(), "matcher_speckleWindowSize": m.getSpeckleWindowSize(), "matcher_numDisparities": m.getNumDisparities(), "matcher_blockSize": m.getBlockSize()}
def old_depth(l, r):
    raw = m.compute(cv2.cvtColor(l, cv2.COLOR_BGR2GRAY), cv2.cvtColor(r, cv2.COLOR_BGR2GRAY)); cv2.filterSpeckles(raw, 0, 50, 2)
    d = raw.astype(np.float32) / 16.0; z = np.zeros_like(d); v = d > 0; z[v] = (M.FOCAL_LENGTH_PX * M.STEREO_BASELINE_M) / d[v]; z[(z < 1.0) | (z > 30.0)] = 0.0; return z
zo = old_depth(L, R); zn = M.front_stereo_depth(L, R, m, scale=1.0)
out["valid_old_postproc_(speckleRange=2)"] = float((zo > 0).mean()); out["valid_new_function_scale1.0"] = float((zn > 0).mean())
out["identical_where_both_valid"] = bool(np.allclose(zo[(zo > 0) & (zn > 0)], zn[(zo > 0) & (zn > 0)]))
out["valid_in_old_but_removed_by_new"] = float(((zo > 0) & (zn == 0)).mean())
print(json.dumps(out, indent=1)); open("final/benchmarks/stereo_regression_check.json", "w").write(json.dumps(out, indent=1))

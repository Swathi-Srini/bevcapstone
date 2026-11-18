"""Final-experiment perception pipeline: documented, measured corrections to the shared code (NEW 2026-11-19).  Nothing in `YOLO+weather module/` or `bev_state/` is edited; every change is an in-process patch.

Three changes, each measured in final/benchmarks (see final/docs/RUNTIME_AND_OPTIMISATION.md):
  1. STEREO POST-PROCESSING (a correction, not an optimisation).  Upstream commit 732fee6 changed `front_stereo_depth` so that cv2.filterSpeckles uses `matcher.getSpeckleRange()` (= 0 for the project matcher) instead of the
     historical 2.  That removes ~77 % of the valid depth pixels (valid fraction 0.463 -> 0.105 on the same frame; values where both are valid are identical).  `front_stereo_depth_fixed` restores speckleRange = 2.
  2. WEATHER: `fast_weather.install()` - bit-identical (verified) per-row transmission; and the stereo pair / monocular views are each weathered ONCE (the historical BuilderEnv weathered the two stereo cameras three times
     and discarded two results).  Noise is still seeded per (scenario, step) with the same seed formula, so A and V see the SAME noise at every step; the random stream differs from the old code because fewer draws are made.
  3. YOLO: the four views are run as ONE batch (`run_yolo_batch`; verified to return identical detections).
`make_pipeline_env()` returns the historical BuilderEnv (bev_rl.adaptive.camera_dagger.make_env, unchanged) with `student_bev` replaced by the version below; the caution estimator hook (env.sensor / env.c_hat) is kept.
"""
import types

import cv2
import numpy as np

SPECKLE_RANGE = 2          # historical value (3355b2d)


def front_stereo_depth_fixed(left_bgr, right_bgr, matcher, scale=1.0):
    import manual_drive_stereo_yolo_weather as M
    h0, w0 = left_bgr.shape[:2]
    if scale < 1.0:
        w, h = max(16, int(round(w0 * scale))), max(16, int(round(h0 * scale)))
        l, r = cv2.resize(left_bgr, (w, h), interpolation=cv2.INTER_AREA), cv2.resize(right_bgr, (w, h), interpolation=cv2.INTER_AREA)
        nd = max(16, int(round(matcher.getNumDisparities() * scale / 16.0)) * 16)
        m = cv2.StereoSGBM_create(minDisparity=matcher.getMinDisparity(), numDisparities=nd, blockSize=matcher.getBlockSize(), P1=matcher.getP1(), P2=matcher.getP2(), disp12MaxDiff=matcher.getDisp12MaxDiff(),
                                  uniquenessRatio=matcher.getUniquenessRatio(), speckleWindowSize=matcher.getSpeckleWindowSize(), speckleRange=matcher.getSpeckleRange(), preFilterCap=matcher.getPreFilterCap(), mode=matcher.getMode())
    else:
        l, r, m = left_bgr, right_bgr, matcher
    raw = m.compute(cv2.cvtColor(l, cv2.COLOR_BGR2GRAY), cv2.cvtColor(r, cv2.COLOR_BGR2GRAY))
    cv2.filterSpeckles(raw, 0, max(2, int(round(50 * scale * scale))), SPECKLE_RANGE)
    disp = raw.astype(np.float32) / 16.0; depth = np.zeros_like(disp); v = disp > 0
    depth[v] = (M.FOCAL_LENGTH_PX * scale * M.STEREO_BASELINE_M) / disp[v]
    depth[(depth < 1.0) | (depth > 30.0)] = 0.0
    if scale < 1.0: depth = cv2.resize(depth, (w0, h0), interpolation=cv2.INTER_NEAREST)
    return depth


def weather_frames(raw, kind, level, seed):
    """Weather each camera once.  Stereo pair: same noise draw on both (apply_synchronized_stereo_weather); monocular views: independent draws from the same seeded stream."""
    from manual_drive_stereo_yolo_weather import apply_synchronized_stereo_weather
    from weather.weather_utils import apply_weather
    if kind == "clear" or level <= 0: return raw
    np.random.seed(seed); out = {}
    out["front_left_camera"], out["front_right_camera"] = apply_synchronized_stereo_weather(raw["front_left_camera"], raw["front_right_camera"], kind, level)
    for n in raw:
        if n not in out: out[n] = apply_weather(raw[n], kind, level)
    return out


def perceive(frames, yolo, matcher, stereo_scale=1.0, imgsz=None):
    """-> (front depth, detections by camera) for already-weathered frames."""
    import bev_state.assembler as A
    from yolo.yolo_utils import run_yolo_batch
    depth = front_stereo_depth_fixed(frames["front_left_camera"], frames["front_right_camera"], matcher, stereo_scale)
    if imgsz: yolo.inference_size = imgsz
    dets = dict(zip(A.YOLO_CAMERAS, run_yolo_batch(yolo, [frames[n] for n in A.YOLO_CAMERAS])))
    return depth, dets


def make_pipeline_env(density, horizon, tag, stereo_scale=1.0, yolo_imgsz=None):
    from bev_rl.adaptive import camera_dagger as cd
    from final.code import fast_weather
    fast_weather.install()
    env = cd.make_env(density, horizon, tag, sensor=False)

    def student_bev(self, light=False):
        from manual_drive_stereo_yolo_weather import CAMERA_RIGS, frame_from_sensor
        kind, level = self.weather
        if light:                                                           # unrecorded teacher-driven step: advance the clocks only (never used in the final evaluation)
            self.step_count += 1
            return None
        raw = {n: frame_from_sensor(self.md, n) for n in CAMERA_RIGS}
        seed = 20261114 + int(self.md.engine.global_seed) * 100003 + self.step_count
        frames = weather_frames(raw, kind, level, seed); self.step_count += 1
        if getattr(self, "sensor", None) is not None: self.c_hat = self.sensor.update(frames["front_left_camera"])
        depth, dets = perceive(frames, self.yolo, self.asm.matcher, stereo_scale, yolo_imgsz)
        self.last_dets = dets; self.last_depth_valid = float((depth > 0).mean())
        return self.builder.build(self.asm.objects_from_detections(dets, depth), self.md)
    env.student_bev = types.MethodType(student_bev, env)
    return env

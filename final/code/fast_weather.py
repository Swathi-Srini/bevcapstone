"""Exact-equivalent accelerated atmospheric attenuation for the NEW weather model (NEW 2026-11-19).

Upstream `weather_utils._atmospheric_attenuation` (used by add_fog and add_rain) evaluates exp(-beta * depth) on a full 1200x900 float32 map although, when no depth map is supplied, the ground-plane depth prior is
constant along each image row.  This module computes the transmission once per ROW (900 values instead of 1.08 M) and broadcasts it.  The arithmetic of every other step is unchanged, so the output is expected to be
BIT-IDENTICAL; `verify()` checks that on real frames and `install()` patches the function in-process only (no source file is modified).  When a depth map IS supplied the upstream function is used unchanged.
"""
import math

import numpy as np


def install():
    import weather.weather_utils as W
    upstream = W._atmospheric_attenuation

    def fast(image, intensity, visibility_m, depth_map_m, airlight=(220, 228, 235)):
        if depth_map_m is not None:
            return upstream(image, intensity, visibility_m, depth_map_m, airlight)
        h = image.shape[0]
        rows = W.ground_plane_depth_prior(image.shape[:2])[:, 0]                       # (h,) float32 - identical values to every column of the upstream map
        beta = -math.log(0.05) / max(visibility_m, 1.0)
        t = np.exp(-beta * rows).astype(np.float32)[:, None, None]                     # (h,1,1) broadcast over width and channels
        source = image.astype(np.float32)
        atmosphere = np.asarray(airlight, dtype=np.float32).reshape(1, 1, 3)
        veiled = source * t + atmosphere * (1.0 - t)
        return np.clip(source * (1.0 - intensity) + veiled * intensity, 0, 255).astype(np.uint8)

    W._upstream_atmospheric_attenuation = upstream
    W._atmospheric_attenuation = fast
    return upstream


def verify(frame, cases=((("fog"), 0.3), ("fog", 0.6), ("fog", 1.0), ("rain", 0.3), ("rain", 0.6), ("rain", 1.0)), seed=123):
    """Return {case: bit_identical} comparing upstream and fast outputs with identical RNG streams."""
    import weather.weather_utils as W
    up = W._upstream_atmospheric_attenuation if hasattr(W, "_upstream_atmospheric_attenuation") else W._atmospheric_attenuation
    fast = W._atmospheric_attenuation
    out = {}
    for kind, lvl in cases:
        W._atmospheric_attenuation = up; np.random.seed(seed); a = W.apply_weather(frame, kind, lvl)
        W._atmospheric_attenuation = fast; np.random.seed(seed); b = W.apply_weather(frame, kind, lvl)
        out[f"{kind}_{lvl}"] = bool(np.array_equal(a, b))
    W._atmospheric_attenuation = fast
    return out

"""Unit tests for the visibility mask (no simulator).  Run:  python -m pytest final/tests/test_visibility_mask.py -q   (import torch first is not needed here)."""
import sys

import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "YOLO+weather module")
from final.code import visibility_mask as VM


def toy_bev():
    b = np.zeros((64, 64), np.float32); b[:, 31] = 0.5; b[:, 24] = 0.8; b[:, 39] = 0.8; b[10:16, 30:34] = 1.0; b[54:59, 30:34] = 0.9; b[0:5, :] = -1.0
    return b


def test_clear_is_bit_identical():
    b = toy_bev(); assert np.array_equal(VM.apply_mask(b, None), b) and VM.apply_mask(b, None) is not b


def test_visible_cells_monotone_in_distance():
    n = [int(VM.mask(v).sum()) for v in (2.0, 4.0, 7.0, 11.0, 15.0, 30.0)]
    assert n == sorted(n) and n[-1] == 4096 and n[0] < 200


def test_hidden_cells_unknown_not_free_and_ego_route_kept():
    b = toy_bev(); out = VM.apply_mask(b, 5.0); hide = ~VM.mask(5.0)
    assert (out[hide & (b == 1.0)] == -1.0).all() and (out[hide & (b == 0.8)] == -1.0).all() and (out[hide & (b == 0.0)] == -1.0).all()
    assert (out[b == 0.9] == 0.9).all()                         # ego always kept
    assert (out[b == 0.5] == 0.5).all()                         # route centreline kept by default
    assert (VM.apply_mask(b, 5.0, mask_route=True)[hide & (b == 0.5)] == -1.0).all()
    assert (out[~hide & (b == 1.0)] == 1.0).all()               # visible vehicles unchanged


def test_distance_is_euclidean_from_ego_origin():
    r, c = np.unravel_index(np.argmin(VM.DIST), VM.DIST.shape)
    assert abs(r - 56) <= 1 and abs(c - 32) <= 1 and VM.DIST.max() > 20
    assert abs(VM.DIST[0, 31] - np.hypot(VM._X[31], 17.5)) < 1e-4


def test_weather_module_distances():
    assert VM.visibility_distance_m("clear", 0.0) is None
    for kind, L, exp in (("fog", 0.5, 7.2), ("fog", 1.0, 2.1), ("rain", 1.0, 7.3), ("rain", 0.5, 11.4)):
        assert abs(VM.visibility_distance_m(kind, L) - exp) < 0.1
    vs = [VM.visibility_distance_m("fog", L) for L in (0.1, 0.3, 0.6, 1.0)]; assert vs == sorted(vs, reverse=True)

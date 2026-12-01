"""Visibility-distance BEV mask (NEW 2026-11-19).  The ONLY place where weather enters the policy's observation.

Weather module  ->  visibility distance V (metres, analytic function of the CONFIGURED weather kind and level; privileged at the environment/pre-processing level)
                ->  spatial mask M over the 64x64 BEV   ->   BEV_visible
The policy receives BEV_visible and ego state.  It receives neither the weather label nor V.

Visibility distance (metres)   `weather.weather_utils.weather_visibility_horizon(kind, level)`  (upstream, unchanged):
    fog : visibility_m = 2 + 118 exp(-2.8 L)          rain: rate = 2 + 78 L mm/h, visibility_m = 120 / (1 + 0.035 rate)          clear / L = 0: None (no mask)
    V = clip(0.231 * visibility_m, 2, 30) m   (0.231 = 50 %-contrast horizon from the same Beer-Lambert model; "not measured from a camera and not a claim about MetaDrive's native rendering").
The BEV reaches 17.5 m ahead, 2.5 m behind and +-10 m sideways, so only V < ~17.5 m changes the observation:  fog 0.25 -> 14.0 m, 0.5 -> 7.2, 0.75 -> 3.8, 1.0 -> 2.0;  rain 0.25 -> 15.8, 0.5 -> 11.4, 0.75 -> 8.9, 1.0 -> 7.3.

Grid geometry (bev_state/assembler.py BEVStateConfig): 64x64, 0.3125 m per cell in both directions; lateral +-10 m (columns 0..63, x = linspace(-10, 10)); forward 17.5 m / rear 2.5 m (rows 0..63,
y = linspace(17.5, -2.5)); the ego vehicle is at (x, y) = (0, 0), i.e. row ~56, column ~32.  Cell coordinates below use the SAME linspace convention as the assembler's camera free-space routine.

Mask definition (decisions, each a design choice and stated as such in the paper):
  * RADIAL (isotropic):  M(i,j) = 1 iff d(i,j) = hypot(x_j, y_i) <= V.  Fog and rain attenuate light in every direction, so an atmospheric visibility distance is a range, not a forward-only band (the upstream
    `_mask_beyond_visibility_range` hides only cells AHEAD of V).  The camera field-of-view structure is NOT re-applied here: the BEV already marks cells outside the four 60-degree camera wedges as unknown, so the
    effective visible set is (camera wedges) AND (d <= V).
  * HIDDEN cells are set to the representation's UNKNOWN value (-1), not 0: `BEV * M` would turn hidden cells into 0 = "free road", which tells the policy that the fog is empty space.  Formally
    BEV_visible = M * BEV + (1 - M) * u with u = -1.  This is the one deviation from the literal formula and is documented.
  * Layers hidden beyond V: observed free space, vehicles (occupied 1.0) and lane boundaries (0.8) - all visual.  Route centreline (0.5) is navigation guidance (HD map / route planner), not an observation of
    the atmosphere, and is kept by default (`mask_route=False`); `mask_route=True` is available as an ablation.
  * The ego marker (0.9) is proprioceptive and is always kept.
  * V = None (clear) returns the BEV unchanged (bit-identical copy).
"""
import numpy as np

UNKNOWN, FREE, ROUTE, BOUNDARY, EGO, OCCUPIED = -1.0, 0.0, 0.5, 0.8, 0.9, 1.0
GRID, LATERAL_M, FORWARD_M, REAR_M = 64, 10.0, 17.5, 2.5
_X = np.linspace(-LATERAL_M, LATERAL_M, GRID, dtype=np.float32)
_Y = np.linspace(FORWARD_M, -REAR_M, GRID, dtype=np.float32)
DIST = np.hypot(_X[None, :], _Y[:, None]).astype(np.float32)           # d(i, j): metres from the ego origin to the cell centre, shape (64, 64)


def visibility_distance_m(kind, level):
    """Visibility distance in metres from the weather module (None for clear)."""
    from weather.weather_utils import weather_visibility_horizon
    return weather_visibility_horizon("none" if kind == "clear" else kind, float(level))


def mask(v_m):
    """Boolean (64, 64) visibility mask M (True = visible)."""
    return np.ones((GRID, GRID), bool) if v_m is None else (DIST <= float(v_m))


def apply_mask(bev, v_m, mask_route=False):
    """BEV_visible = M * BEV + (1 - M) * UNKNOWN, keeping the ego marker (and, by default, the route centreline)."""
    if v_m is None: return bev.copy()
    hide = ~mask(v_m)
    keep = np.isclose(bev, EGO, atol=1e-3)
    if not mask_route: keep |= np.isclose(bev, ROUTE, atol=1e-3)
    out = bev.copy(); out[hide & ~keep] = UNKNOWN
    return out

"""Visibility-masked BEV driving environment (NEW 2026-11-19).  Weather module -> visibility distance -> BEV mask -> masked BEV -> policy.

Observation (what reaches the network - and ONLY this):
    "bev"    (1, 64, 64) float32   the 64x64 BEV (simulator-object footprints rasterised by the ORIGINAL BEVStateAssembler.build_bev_grid + HD-map route/boundary overlay), then BEV_visible = apply_mask(BEV, V).
    "scalar" (6,) float32          ego state [speed, route fraction, lateral, heading error, curvature ahead, distance to goal], normalised with the checkpoint's (mean, std), channels 2-4 zeroed (ov_split design: the
                                   overlay BEV carries lateral / heading / curvature).  Identical to bev_rl.adaptive.caution.prep, i.e. to what the historical OV-Split policy (Model A) was trained on.
No weather label, no visibility value, no caution scalar and no target speed is given to the policy.

Underlying BEV: simulator vehicle footprints (ideal detector) - NO camera, weather image filter, YOLO or stereo depth is run (so the broken upstream stereo path is not involved).  This is a stated privileged choice at the
environment level, the same for every arm.  MetaDrive configuration = bev_rl.adaptive.env.make_md (no sensors, density 0.05 by default), friction constant (no weather physics).
Reward (training only; never an observation): bev_rl.reward.step_reward (progress, lateral / heading error, smoothness, over-speed above 12 m/s, still-penalty, +20 success, -10 crash / off-road) minus
lambda_e * Wh per step (bev_rl.energy via AdaptiveEnv; default lambda_e = 0).  There is NO visibility-dependent target speed or caution term in the reward.
Weather per episode: given (evaluation) or sampled (training) from `sample_weather`.  info carries V and the weather for logging only.
"""
import torch  # noqa: F401  (must precede metadrive; also needed inside SubprocVecEnv workers)
import numpy as np
import gymnasium as gym
from gymnasium import spaces

from bev_rl.adaptive.caution import CautionEnv, KEEP
from bev_rl.adaptive.env import SCALE
from final.code import visibility_mask as VM

A_CKPT = "bev_rl/adaptive/results/camera_dagger_final/e2e_ov_split_final/best.pt"


def sample_weather(rng, p_clear=0.25, lo=0.1, hi=1.0):
    u = rng.random()
    if u < p_clear: return ("clear", 0.0)
    return (("fog" if rng.random() < 0.5 else "rain"), float(rng.uniform(lo, hi)))


class MaskedBEVEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, seeds, *, weather=None, traffic_density=0.05, horizon=800, masked=True, mask_route=False, lambda_e=0.0, sample_seed=0, mu=None, sd=None, p_clear=0.25):
        super().__init__()
        self.core = CautionEnv(list(seeds), [("clear", 0.0)], dropout=False, traffic_density=traffic_density, horizon=horizon, sample_seed=sample_seed, lambda_e=lambda_e)
        self.fixed_weather, self.masked, self.mask_route, self.p_clear = weather, masked, mask_route, p_clear
        self.rng = np.random.default_rng(sample_seed + 101); self.seeds = list(seeds)
        self.mu = np.asarray(mu, np.float32); self.sd = np.asarray(sd, np.float32)
        self.observation_space = spaces.Dict({"bev": spaces.Box(-1.0, 1.0, (1, 64, 64), np.float32), "scalar": spaces.Box(-np.inf, np.inf, (6,), np.float32)})
        self.action_space = spaces.Box(-1.0, 1.0, (2,), np.float32)
        self.V = None; self.kind, self.level = "clear", 0.0

    def _obs(self, o):
        from bev_rl.adaptive.spec_bev import overlay_github_bev
        bev = overlay_github_bev(self.core.asm.build_bev_grid(self.core.truth_objects()), self.core.md)
        self.raw_bev = bev
        vis = VM.apply_mask(bev, self.V, self.mask_route) if self.masked else bev
        raw = (o[:6] * SCALE).astype(np.float32)
        return {"bev": vis[None].astype(np.float32), "scalar": (((raw - self.mu) / self.sd) * KEEP).astype(np.float32)}

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        o = options or {}
        sc = int(o["scenario_seed"]) if "scenario_seed" in o else int(self.rng.choice(self.seeds))
        w = tuple(o["weather"]) if "weather" in o else (tuple(self.fixed_weather) if self.fixed_weather else sample_weather(self.rng, self.p_clear))
        self.kind, self.level = w[0], float(w[1]); self.V = VM.visibility_distance_m(self.kind, self.level)
        obs, _ = self.core.reset(options={"scenario_seed": sc, "weather": ("clear", 0.0)})      # core weather stays clear: weather enters ONLY through the mask
        self.scenario = sc
        return self._obs(obs), {"V": self.V, "weather": w, "scenario": sc}

    def step(self, action):
        obs, r, term, trunc, out = self.core.step(np.asarray(action, np.float32))
        out = dict(out); out["V"] = self.V; out["weather"] = (self.kind, self.level)
        return self._obs(obs), float(r), bool(term), bool(trunc), out

    def close(self):
        self.core.close()

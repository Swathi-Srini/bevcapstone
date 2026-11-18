"""Pilot of the visibility-masked BEV pipeline (NEW 2026-11-19): mask geometry, clear-weather preservation, observation reaching the network, complete clear / fog / rain episodes.

    python final/code/pilot_mask.py --seeds 6900-6902 --out final/results/pilot_mask
Arms (all on the SAME scenes, same env, same BEV builder):  A = frozen historical OV-Split policy, UNMASKED BEV;  A_masked = the same frozen network, BEV masked by the weather's visibility distance.
Pilot seeds 6900-6902 are never used for training, validation or the final evaluation.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
import torch
import numpy as np

sys.path.insert(0, ".")
from final.code import visibility_mask as VM
from final.code.masked_env import MaskedBEVEnv, A_CKPT


def load_a():
    from bev_policy.model import BEVScalarPolicy
    ck = torch.load(A_CKPT, map_location="cpu", weights_only=True); net = BEVScalarPolicy(1, 6, 0); net.load_state_dict(ck["model_state"]); net.eval()
    return net, np.asarray(ck["scalar_mean"], np.float32), np.asarray(ck["scalar_std"], np.float32)


def act(net, obs):
    with torch.no_grad(): return net(torch.from_numpy(obs["bev"][None]), torch.from_numpy(obs["scalar"][None])).squeeze(0).numpy()


def run_episode(env, net, seed, weather, horizon, grab_steps=()):
    obs, info = env.reset(options={"scenario_seed": seed, "weather": weather}); t0 = time.time(); sp, grabs, n = [], {}, 0; tens = []
    while True:
        if n in grab_steps: grabs[n] = env.raw_bev.copy()
        a = act(net, obs); obs, r, te, tr, out = env.step(a); n += 1; sp.append(float(env.core.md.agent.speed))
        if n == 5: tens = [float(obs["bev"].min()), float(obs["bev"].max()), float((obs["bev"] == -1).mean()), obs["scalar"].round(2).tolist()]
        if te or tr: break
    return {"outcome": out["outcome"], "steps": n, "route_completion": float(out["route_completion"]), "mean_speed": float(np.mean(sp)), "energy_wh": float(out["energy_wh"]), "wall_s": round(time.time() - t0, 1),
            "steps_per_s": round(n / (time.time() - t0), 1), "V": info["V"], "obs_stats_step5(min,max,frac_unknown,scalar)": tens}, grabs


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seeds", default="6900-6902"); ap.add_argument("--out", type=Path, required=True); ap.add_argument("--horizon", type=int, default=800); a = ap.parse_args()
    lo, hi = (a.seeds.split("-") + [a.seeds])[:2]; seeds = list(range(int(lo), int(hi) + 1)); a.out.mkdir(parents=True, exist_ok=True)
    net, mu, sd = load_a(); res = {"geometry": {}, "episodes": []}
    # ---- 1. geometry: visible-cell counts vs weather level, clear preserved
    for kind in ("fog", "rain"):
        for L in (0.0, 0.1, 0.25, 0.5, 0.75, 1.0):
            V = VM.visibility_distance_m(kind, L); res["geometry"][f"{kind}_{L}"] = {"V_m": V, "visible_cells": int(VM.mask(V).sum()), "of": 4096, "visible_fraction": float(VM.mask(V).mean())}
    # ---- 2. episodes
    env = MaskedBEVEnv(seeds, traffic_density=0.05, horizon=a.horizon, masked=False, mu=mu, sd=sd)           # ONE MetaDrive engine per process; arms differ only in env.masked
    grabbed = None
    for seed in seeds:
        for w in (("clear", 0.0), ("fog", 1.0), ("rain", 1.0)):
            for arm in ("A", "A_masked"):
                env.masked = (arm == "A_masked"); r, g = run_episode(env, net, seed, w, a.horizon, grab_steps=(60, 120, 180) if (arm == "A" and w[0] == "clear") else ()); r.update(arm=arm, seed=seed, weather=list(w)); res["episodes"].append(r)
                if g and grabbed is None:
                    k = max(g, key=lambda s: int((g[s] == 1.0).sum())); grabbed = (g[k], seed, k)
                print(json.dumps(r), flush=True)
    # ---- 3. clear preserved bit-identically; progressive restriction on a real BEV
    if grabbed is not None:
        bev, s, k = grabbed; res["clear_masked_bit_identical"] = bool(np.array_equal(VM.apply_mask(bev, None), bev)); res["scene"] = {"seed": s, "step": k, "occupied_cells": int((bev == 1.0).sum())}
        res["visible_obstacle_cells"] = {f"{kd}_{L}": int((VM.apply_mask(bev, VM.visibility_distance_m(kd, L)) == 1.0).sum()) for kd in ("fog", "rain") for L in (0.0, 0.25, 0.5, 0.75, 1.0)}
        np.save(a.out / "scene_bev.npy", bev)
    (a.out / "pilot.json").write_text(json.dumps(res, indent=1))
    env.close()


if __name__ == "__main__":
    main()

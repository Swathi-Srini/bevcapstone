"""Paired evaluation of arms on the visibility-masked BEV environment (NEW 2026-11-19).  Resumable; one JSON per (arm, weather, seed); strided over worker processes.

    python final/code/evaluate_arms.py --arms A,A_masked,B=final/checkpoints/<run>/best.zip --conds "clear:0;fog:0.5;fog:1.0;rain:0.5;rain:1.0" --seeds 6000-6039 --density 0.05 --horizon 1600 \
        --out final/results/<name> --worker 1 --nworkers 4

Arms   A         frozen historical OV-Split imitation policy (BC / DAgger), UNMASKED BEV in every weather (it does not see the weather at all)
       A_masked  the same frozen network on the MASKED BEV (what a non-adaptive policy experiences under the new observation restriction)
       B=<zip>   BC-initialised PPO policy (deterministic actions) on the MASKED BEV
All arms: same env class, same BEV construction, same scenario seed, density, horizon, vehicle, energy model (bev_rl/energy.py, simulator mass).  Weather enters ONLY through the visibility mask.
Per-step trace (speed, steer, throttle/brake, privileged bumper gap [logged, never used for control], visibility distance) is stored for the behaviour analysis.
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
from final.code.masked_env import MaskedBEVEnv, A_CKPT

EGO_LEN = 4.5


def lead_gap(env):
    try:
        g = [o.y_forward_m - 0.5 * (o.length_m + EGO_LEN) for o in env.core.truth_objects() if abs(o.x_right_m) < 1.6 and o.y_forward_m > 0]
        return float(min(g)) if g else None
    except Exception:
        return None


def load_a():
    from bev_policy.model import BEVScalarPolicy
    ck = torch.load(A_CKPT, map_location="cpu", weights_only=True); net = BEVScalarPolicy(1, 6, 0); net.load_state_dict(ck["model_state"]); net.eval()
    return net, np.asarray(ck["scalar_mean"], np.float32), np.asarray(ck["scalar_std"], np.float32)


def make_actor(arm, net):
    if arm in ("A", "A_masked"):
        def f(obs):
            with torch.no_grad(): return net(torch.from_numpy(obs["bev"][None]), torch.from_numpy(obs["scalar"][None])).squeeze(0).numpy()
        return f
    from bev_policy.ppo import BCAnchoredPPO
    m = BCAnchoredPPO.load(arm.split("=", 1)[1], device="cpu")
    return lambda obs: m.predict(obs, deterministic=True)[0]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--arms", required=True); ap.add_argument("--conds", required=True); ap.add_argument("--seeds", required=True); ap.add_argument("--density", type=float, default=0.05)
    ap.add_argument("--horizon", type=int, default=1600); ap.add_argument("--out", type=Path, required=True); ap.add_argument("--worker", type=int, default=1); ap.add_argument("--nworkers", type=int, default=1); ap.add_argument("--mask-route", action="store_true"); a = ap.parse_args()
    lo, hi = (a.seeds.split("-") + [a.seeds])[:2]; seeds = list(range(int(lo), int(hi) + 1)); conds = [(c.split(":")[0], float(c.split(":")[1])) for c in a.conds.split(";")]; arms = a.arms.split(",")
    (a.out / "episodes").mkdir(parents=True, exist_ok=True); torch.set_num_threads(1)
    net, mu, sd = load_a(); actors = {arm: make_actor(arm, net) for arm in arms}
    env = MaskedBEVEnv(seeds, traffic_density=a.density, horizon=a.horizon, masked=True, mask_route=a.mask_route, mu=mu, sd=sd)
    tasks = [(arm, c, s) for s in seeds for c in conds for arm in arms]
    for i, (arm, (kind, level), seed) in enumerate(tasks):
        if i % a.nworkers != a.worker - 1: continue
        name = f"{arm.split('=')[0]}__{kind}_{level}__s{seed}"; res = a.out / "episodes" / f"{name}.json"
        if res.exists(): continue
        env.masked = arm != "A"; t0 = time.time(); obs, info = env.reset(options={"scenario_seed": seed, "weather": (kind, level)}); tr = {k: [] for k in ("speed", "steer", "throttle", "gap")}
        while True:
            act = np.asarray(actors[arm](obs), np.float32); tr["speed"].append(float(env.core.md.agent.speed)); tr["steer"].append(float(act[0])); tr["throttle"].append(float(act[1])); tr["gap"].append(lead_gap(env))
            obs, r, te, tru, out = env.step(act)
            if te or tru: break
        dk = max(out["distance_m"] / 1000.0, 1e-3); gaps = [g for g in tr["gap"] if g is not None]
        rec = {"arm": arm.split("=")[0], "weather": f"{kind}:{level}", "kind": kind, "level": level, "seed": seed, "V_m": info["V"], "outcome": out["outcome"], "steps": int(out["steps"]), "duration_s": out["steps"] * 0.1,
               "route_completion": float(out["route_completion"]), "energy_wh": float(out["energy_wh"]), "distance_m": float(out["distance_m"]), "wh_per_km": float(out["energy_wh"] / dk), "mean_speed": float(out["mean_speed"]),
               "min_gap_m": float(min(gaps)) if gaps else None, "horizon": a.horizon, "density": a.density, "mask_route": a.mask_route, "wall_s": round(time.time() - t0, 1), "trace": tr}
        res.write_text(json.dumps(rec)); print(json.dumps({k: v for k, v in rec.items() if k != "trace"}), flush=True)
    env.close()


if __name__ == "__main__":
    main()

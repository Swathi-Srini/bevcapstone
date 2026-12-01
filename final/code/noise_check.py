"""How much gSDE exploration noise can the initial (imitation) policy tolerate?  Training-seed check (NEW 2026-11-19).  Clear weather, TRAIN scenes 7000-7009, stochastic policy, no update.

    python final/code/noise_check.py --log-std -1.5 -2.5 -3.5
In r1/r2 the SB3 default init (log_std = -1.5, std 0.22) made the stochastic policy leave the road in almost every training episode (outcomes in train_episodes.jsonl), so PPO had almost no successful trajectories to learn from.
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
import torch
import numpy as np

sys.path.insert(0, ".")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--log-std", type=float, nargs="+", required=True); ap.add_argument("--out", type=Path, default=Path("final/results/noise_check.json")); a = ap.parse_args()
    from stable_baselines3.common.vec_env import DummyVecEnv
    from bev_policy.ppo import build_bc_initialized_ppo
    from final.code.masked_env import MaskedBEVEnv, A_CKPT
    ck = torch.load(A_CKPT, map_location="cpu", weights_only=True); mu = np.asarray(ck["scalar_mean"], np.float32); sd = np.asarray(ck["scalar_std"], np.float32)
    seeds = list(range(7000, 7010)); venv = DummyVecEnv([lambda: MaskedBEVEnv(seeds, traffic_density=0.10, horizon=800, masked=True, mu=mu, sd=sd)])
    model = build_bc_initialized_ppo(venv, Path(A_CKPT), device="cpu", seed=0); res = {}
    for ls in a.log_std:
        with torch.no_grad(): model.policy.log_std.fill_(ls)
        outs = []
        for s in seeds:
            obs = venv.env_method("reset", options={"scenario_seed": s, "weather": ("clear", 0.0)})[0][0]; model.policy.reset_noise(1); n = 0
            while True:
                act, _ = model.predict({k: v[None] for k, v in obs.items()}, deterministic=False)
                obs, r, te, tr, info = venv.envs[0].step(act[0]); n += 1
                if te or tr: break
            outs.append(info["outcome"])
        res[str(ls)] = {"std": float(np.exp(ls)), "outcomes": {o: outs.count(o) for o in set(outs)}}; print(ls, res[str(ls)], flush=True)
    a.out.write_text(json.dumps(res, indent=1)); venv.close()


if __name__ == "__main__":
    main()

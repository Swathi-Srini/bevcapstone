"""Does the policy respond to the visibility mask?  Open-loop sensitivity test (NEW 2026-11-19).  No training, no evaluation episodes counted.

    python final/code/policy_response.py --ppo final/checkpoints/r1/best.zip --out final/results/policy_response_r1
States: clear-weather states visited by the frozen imitation policy A on the VALIDATION scenes (6500-6502; density 0.10), saved every 5th step: (unmasked BEV, ego scalars, privileged lead gap).
For each visibility distance V (the weather module's values for fog/rain levels 0.25 / 0.5 / 0.75 / 1.0, plus none) the SAME states are masked and fed to A and to the PPO policy (deterministic).  Reported per V:
mean longitudinal command (throttle > 0 / brake < 0), mean |steering|, and the same restricted to states that have a vehicle within 20 m ahead in the ego lane (privileged, only to select states).
The PPO policy never receives V; any dependence of its command on V is learned from the masked BEV alone.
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
from final.code import visibility_mask as VM
from final.code.masked_env import MaskedBEVEnv
from final.code.evaluate_arms import load_a, lead_gap


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--ppo", required=True); ap.add_argument("--out", type=Path, required=True); ap.add_argument("--density", type=float, default=0.10); a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    net, mu, sd = load_a(); env = MaskedBEVEnv([6500, 6501, 6502], traffic_density=a.density, horizon=800, masked=False, mu=mu, sd=sd); S = []
    for seed in (6500, 6501, 6502):
        obs, _ = env.reset(options={"scenario_seed": seed, "weather": ("clear", 0.0)}); n = 0
        while True:
            with torch.no_grad(): act = net(torch.from_numpy(obs["bev"][None]), torch.from_numpy(obs["scalar"][None])).squeeze(0).numpy()
            if n % 5 == 0: S.append((env.raw_bev.copy(), obs["scalar"].copy(), lead_gap(env)))
            obs, r, te, tr, out = env.step(act); n += 1
            if te or tr: break
    env.close()
    from bev_policy.ppo import BCAnchoredPPO
    ppo = BCAnchoredPPO.load(a.ppo, device="cpu"); lead = np.array([g is not None and g < 20.0 for _, _, g in S])
    grid = [("clear", None)] + [(f"{k}_{L}", VM.visibility_distance_m(k, L)) for k in ("rain", "fog") for L in (0.25, 0.5, 0.75, 1.0)]
    res = {"n_states": len(S), "n_states_with_lead_vehicle_within_20m": int(lead.sum()), "per_visibility": {}}
    for name, V in sorted(grid, key=lambda t: (t[1] is not None, -(t[1] or 0))):
        B = torch.from_numpy(np.stack([VM.apply_mask(b, V)[None] for b, _, _ in S]).astype(np.float32)); Sc = torch.from_numpy(np.stack([s for _, s, _ in S]).astype(np.float32))
        with torch.no_grad(): aa = net(B, Sc).numpy()
        pa = ppo.predict({"bev": B.numpy(), "scalar": Sc.numpy()}, deterministic=True)[0]
        row = {"V_m": V}
        for nm, x in (("A", aa), ("PPO", pa)):
            row[nm] = {"mean_long_cmd": float(x[:, 1].mean()), "mean_abs_steer": float(np.abs(x[:, 0]).mean()), "mean_long_cmd_lead_states": float(x[lead, 1].mean()) if lead.any() else None}
        res["per_visibility"][name] = row
    (a.out / "policy_response.json").write_text(json.dumps(res, indent=1))
    for k, v in res["per_visibility"].items(): print(f"{k:10s} V={v['V_m'] if v['V_m'] is None else round(v['V_m'], 1)}  A long={v['A']['mean_long_cmd']:+.3f}  PPO long={v['PPO']['mean_long_cmd']:+.3f}  PPO|steer|={v['PPO']['mean_abs_steer']:.3f}  lead-states PPO={v['PPO']['mean_long_cmd_lead_states']}")


if __name__ == "__main__":
    main()

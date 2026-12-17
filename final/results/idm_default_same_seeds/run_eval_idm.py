"""MetaDrive's stock IDMPolicy (default parameters) on Model B's seeds.  A PRIVILEGED REFERENCE: it reads true simulator state, not the camera.

    python final/idm_default_same_seeds_2026-12-01/run_eval_idm.py --check 32000     # same fixed actions as the vcam check; compare with Model B's environment
    python final/idm_default_same_seeds_2026-12-01/run_eval_idm.py                   # seeds 32000-32049, one episode each

Weather in this study changes only camera pixels (friction is constant), so this driver's episode is the same in all 7 conditions: one run per seed.
Same MetaDrive config (camera-free), density 0.05, horizon 1600, AdaptiveEnv.step scoring and row definitions as Model B.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
import torch  # noqa: F401  (must precede metadrive on this machine)
import numpy as np

sys.path.insert(0, ".")

HERE = Path(__file__).resolve().parent
CHECK_B = HERE.parent / "vcam_same_seeds_2026-12-01"
DENSITY, HORIZON, NUM_SCENARIOS, HARD_BRAKE = 0.05, 1600, 40000, -2.0


def make_env():
    import bev_state  # noqa
    from metadrive import MetaDriveEnv
    from bev_rl.adaptive.caution import CautionEnv

    class NoCamEnv(CautionEnv):
        def __init__(self):
            super().__init__(list(range(2000, 3000)), [("clear", 0.0)], dropout=False, traffic_density=DENSITY, horizon=HORIZON, sample_seed=77)
            self.md.close()
            self.md = MetaDriveEnv({"manual_control": False, "use_render": False, "image_observation": False, "traffic_density": DENSITY,
                                    "num_scenarios": NUM_SCENARIOS, "start_seed": 10, "horizon": HORIZON, "decision_repeat": 5, "random_agent_model": False,
                                    "random_lane_width": True, "random_lane_num": True, "out_of_route_done": True, "on_continuous_line_done": False, "log_level": 50})
    return NoCamEnv()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", type=int)
    a = ap.parse_args()
    env = make_env()
    if a.check is not None:
        env.reset(options={"scenario_seed": a.check, "weather": ("clear", 0.0)})
        log = []
        for _ in range(150):
            _, _, te, tr, info = env.step(np.array([0.0, 0.35], np.float32))
            log.append([round(float(v), 4) for v in env.md.agent.position] + [round(float(info["energy_wh"]), 5), round(float(info["distance_m"]), 4)]
                       + sorted([round(float(v.position[0]), 3), round(float(v.position[1]), 3)] for v in env.md.engine.traffic_manager.vehicles))
            if te or tr:
                break
        ref = json.loads((CHECK_B / f"check_modelB_s{a.check}.json").read_text())
        print("CHECK seed", a.check, "identical to Model B environment:", ref["log"] == json.loads(json.dumps(log)), flush=True)
        env.md.close()
        return
    from metadrive.policy.idm_policy import IDMPolicy
    (HERE / "episodes").mkdir(parents=True, exist_ok=True)
    for seed in range(32000, 32050):
        res = HERE / "episodes" / f"idm__s{seed}.json"
        if res.exists():
            continue
        t0 = time.time()
        env.reset(options={"scenario_seed": seed, "weather": ("clear", 0.0)})
        driver = IDMPolicy(env.md.agent, env.md.engine.global_seed)
        speeds = []
        while True:
            act = np.clip(np.asarray(driver.act(), np.float32)[:2], -1, 1)
            speeds.append(float(env.md.agent.speed))
            _, _, te, tr, info = env.step(act)
            if te or tr:
                break
        sp = np.asarray(speeds, float)
        dec = np.diff(sp) / 0.1 if len(sp) > 1 else np.zeros(0)
        hb = dec < HARD_BRAKE
        row = {"model": "idm_default", "seed": seed, "outcome": info["outcome"], "steps": int(info["steps"]), "duration_s": info["steps"] * 0.1,
               "route_completion": float(info["route_completion"]), "energy_wh": float(info["energy_wh"]), "distance_m": float(info["distance_m"]),
               "wh_per_km": float(info["energy_wh"] / max(info["distance_m"] / 1000.0, 1e-3)), "mean_speed": float(info["mean_speed"]), "max_speed": float(sp.max()),
               "hard_brake_events": int(np.sum(hb & ~np.r_[False, hb[:-1]])) if len(hb) else 0, "wall_s": round(time.time() - t0)}
        res.write_text(json.dumps({"seed": seed, "row": row, "trace": {"speed": speeds}}))
        print(json.dumps(row), flush=True)
    env.md.close()
    print("DONE", flush=True)


if __name__ == "__main__":
    main()

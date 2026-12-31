"""No-caution counterpart of Model B's camera DAgger (camera_dagger_severity.py).

Same pipeline, teacher (cs0_g4.0, slows with the true weather level), training weathers, scenario seeds,
episodes per round, rounds, horizon, density, action noise, beta schedule, optimiser and epochs.
The one intended difference: the STUDENT has no caution input (weather_dim = 0), so it starts from the
no-caution sibling runs/ov_split/best.pt instead of runs/caut_a/best.pt.

    python -m bev_rl.adaptive.camera_dagger_nocaution collect  --round 0
    python -m bev_rl.adaptive.camera_dagger_nocaution train    --round 0
    python -m bev_rl.adaptive.camera_dagger_nocaution validate --round 3      (clear only, sanity gate)
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
from bev_rl.adaptive import camera_dagger as cd
from bev_rl.adaptive import camera_dagger_severity as sev   # task list and weathers of Model B

ROOT = Path("bev_rl/adaptive/results/camera_dagger_nocaution")
NAME = "e2e_nocaut"
ROUNDS = 4                                                    # Model B: rounds 0-3, final round used
cd.ROOT = ROOT
cd.MODELS["nocaut"] = dict(init="bev_rl/adaptive/runs/ov_split/best.pt", name=NAME, teacher="cs0_g4.0",
                           weather=sev.TRAIN_WEATHER, uses_c=False, epochs0=18, epochs=6,
                           val_weather=[("clear", 0.0)], val_horizon=sev.VAL_HORIZON)


def drive(env, torch, net, mu, sd, seed, weather, teacher_c, beta, rng, noise, max_steps=None):
    """One episode. teacher_c is None for validation (student drives, nothing recorded)."""
    from bev_rl.adaptive.env import SCALE
    o, _ = env.reset(options={"scenario_seed": seed, "weather": weather})
    env.drng = np.random.default_rng(seed * 7 + 1)
    teacher = None if teacher_c is None else cd.teacher_driver(cd.MODELS["nocaut"]["teacher"], env, teacher_c)
    B, S, Y, step = [], [], [], 0
    while True:
        teacher_drives = teacher is not None and (net is None or rng.random() < beta)
        bev = env.student_bev()
        raw = (o[:6] * SCALE).astype(np.float32)
        if teacher is not None:
            label = teacher(env)
            B.append(np.rint(bev * 10).astype(np.int8)); S.append(raw); Y.append(label)
        action = label if teacher_drives else cd.student_act(net, False, torch, bev, raw, 0.0, mu, sd)
        step += 1
        if teacher is not None:
            action = np.clip(action + rng.normal(0, noise, 2), -1, 1).astype(np.float32)
        o, _, terminated, truncated, info = env.step(action)
        if terminated or truncated or (max_steps and step >= max_steps):
            return B, S, Y, step, info, terminated or truncated


def collect(a):
    cd.verify_frozen()
    import torch
    torch.set_num_threads(2)
    rdir = ROOT / NAME / f"round{a.round}"
    beta = 1.0 if a.round == 0 else 0.5 ** a.round
    net = mu = sd = None
    if a.round > 0:
        net, mu, sd = cd.load_net(ROOT / NAME / f"iter_{a.round - 1}.pt", False, torch)
    env = None
    for d, k, seed, w, c in sev.round_tasks(a.round):
        out = rdir / f"d{d}_k{k}_s{seed}.npz"
        if out.exists():
            continue
        if env is None:
            env = cd.make_env(d, 600, a.round * 100 + 1, sensor=False)
        rng = np.random.default_rng([a.round, int(round(d * 100)), k, 99])
        t0 = time.time()
        B, S, Y, step, info, done = drive(env, torch, net, mu, sd, seed, w, c, beta, rng, a.noise, a.smoke)
        if a.smoke:
            print(f"smoke: {step} steps in {time.time() - t0:.0f} s", flush=True)
            break
        rdir.mkdir(parents=True, exist_ok=True)
        part = out.with_suffix(".part")
        with part.open("wb") as f:
            np.savez_compressed(f, B=np.stack(B), S=np.stack(S), Y=np.stack(Y),
                                C=np.full(len(B), c, np.float32), c=np.float32(c), weather=f"{w[0]}:{w[1]}",
                                density=d, seed=seed, outcome=str(info["outcome"]), teacher_drove=np.float32(beta))
        part.replace(out)
        print(json.dumps({"round": a.round, "seed": seed, "weather": f"{w[0]}:{w[1]}", "steps": step,
                          "outcome": info["outcome"], "wall_s": round(time.time() - t0)}), flush=True)
    if env is not None:
        env.md.close()


def validate(a):
    cd.verify_frozen()
    import torch
    torch.set_num_threads(2)
    net, mu, sd = cd.load_net(ROOT / NAME / f"iter_{a.round}.pt", False, torch)
    vdir = ROOT / NAME / f"val_round{a.round}"
    vdir.mkdir(parents=True, exist_ok=True)
    env = None
    for seed in sev.VAL_SEEDS:
        out = vdir / f"clear_0.0__s{seed}.json"
        if out.exists():
            continue
        env = env or cd.make_env(0.05, sev.VAL_HORIZON, 5000 + a.round, sensor=False)
        t0 = time.time()
        *_, step, info, _ = drive(env, torch, net, mu, sd, seed, ("clear", 0.0), None, 0.0, None, 0.0)
        out.write_text(json.dumps({"seed": seed, "outcome": info["outcome"], "steps": step,
                                   "wall_s": round(time.time() - t0)}))
        print(f"validation clear seed {seed}: {info['outcome']} after {step} steps", flush=True)
    if env is not None:
        env.md.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["collect", "train", "validate", "freeze"])
    ap.add_argument("--round", type=int, default=0)
    ap.add_argument("--noise", type=float, default=0.1)
    ap.add_argument("--smoke", type=int, default=0, help="collect: stop after N steps and save nothing")
    args = ap.parse_args()
    args.model = "nocaut"
    {"collect": collect, "train": cd.train, "validate": validate, "freeze": cd.freeze}[args.cmd](args)

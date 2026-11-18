"""BC-initialised PPO fine-tuning on the visibility-masked BEV (NEW 2026-11-19).  Resumable; validation-based checkpoint selection.

    python final/code/train_ppo_masked.py --run r1 --timesteps 1000000 --envs 8

Initialisation  frozen historical OV-Split imitation policy (A_CKPT: BEVScalarPolicy(1,6,0), identical architecture to the SB3 actor via bev_policy.ppo.build_bc_initialized_ppo - reused unchanged).
Observation     what masked_env.MaskedBEVEnv returns: masked BEV (1,64,64) + 6 ego scalars.  No weather label / visibility value / caution.
Training weather  per episode: clear 25 %, fog 37.5 % (level ~ U(0.1, 1.0)), rain 37.5 % (U(0.1, 1.0)); scenario seeds from the TRAIN pool.
Validation      separate seeds (VAL_SEEDS) on clear / fog 0.5 / fog 1.0 / rain 0.5 / rain 1.0; the best checkpoint is chosen by validation success (ties: route completion).  The final-evaluation seeds are never touched.
Learning-signal diagnostics at every validation: parameter distance from the initial policy, mean |action - A's action| on a fixed batch of masked observations, approx KL / clip fraction / explained variance (SB3 logger CSV).
BC anchor        small action-matching MSE to the frozen initial policy on the observations it is trained on (coefficient --bc-coef; it anchors the clear-weather behaviour; it is NOT a teacher with access to hidden cells).
"""
import argparse
import functools
import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
import torch
import numpy as np

sys.path.insert(0, ".")
TRAIN_SEEDS = list(range(7000, 7500)); VAL_SEEDS = list(range(6500, 6505))
VAL_CONDS = [("clear", 0.0), ("fog", 0.5), ("fog", 1.0), ("rain", 0.5), ("rain", 1.0)]


def make_train_env(rank, density, horizon, seed, mu, sd):
    from final.code.masked_env import MaskedBEVEnv
    return MaskedBEVEnv(TRAIN_SEEDS, traffic_density=density, horizon=horizon, masked=True, sample_seed=seed * 100 + rank, mu=mu, sd=sd)


def validate(model, density, horizon, mu, sd, env_cache={}):
    from final.code.masked_env import MaskedBEVEnv
    if "env" not in env_cache: env_cache["env"] = MaskedBEVEnv(VAL_SEEDS, traffic_density=density, horizon=horizon, masked=True, mu=mu, sd=sd)
    env = env_cache["env"]; rows = []
    for kind, level in VAL_CONDS:
        for s in VAL_SEEDS:
            obs, _ = env.reset(options={"scenario_seed": s, "weather": (kind, level)}); sp = []
            while True:
                a, _ = model.predict(obs, deterministic=True); obs, r, te, tr, out = env.step(a); sp.append(float(env.core.md.agent.speed))
                if te or tr: break
            rows.append({"kind": kind, "level": level, "seed": s, "outcome": out["outcome"], "route_completion": float(out["route_completion"]), "mean_speed": float(np.mean(sp)), "energy_wh": float(out["energy_wh"])})
    succ = float(np.mean([r["outcome"] == "success" for r in rows])); rc = float(np.mean([r["route_completion"] for r in rows]))
    per = {f"{k}:{l}": float(np.mean([r["outcome"] == "success" for r in rows if r["kind"] == k and r["level"] == l])) for k, l in VAL_CONDS}
    return {"success": succ, "route_completion": rc, "per_condition_success": per, "mean_speed": float(np.mean([r["mean_speed"] for r in rows])), "episodes": rows}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--timesteps", type=int, default=1_000_000); ap.add_argument("--envs", type=int, default=8); ap.add_argument("--n-steps", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=512); ap.add_argument("--lr", type=float, default=3e-5); ap.add_argument("--epochs", type=int, default=4); ap.add_argument("--target-kl", type=float, default=0.02)
    ap.add_argument("--bc-coef", type=float, default=0.1); ap.add_argument("--density", type=float, default=0.10); ap.add_argument("--horizon", type=int, default=800); ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--eval-every", type=int, default=50_000); ap.add_argument("--warmup-steps", type=int, default=40_000); ap.add_argument("--log-std-init", type=float, default=-3.0); ap.add_argument("--train-extractor-after", type=int, default=-1); ap.add_argument("--vec", choices=["subproc", "dummy"], default="subproc"); a = ap.parse_args()
    from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv, VecNormalize
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.logger import configure
    from bev_policy.ppo import BCAnchoredPPO, build_bc_initialized_ppo
    from bev_policy.model import BEVScalarPolicy
    from final.code.masked_env import A_CKPT
    ck = torch.load(A_CKPT, map_location="cpu", weights_only=True); mu = np.asarray(ck["scalar_mean"], np.float32); sd = np.asarray(ck["scalar_std"], np.float32)
    out = Path("final/checkpoints") / a.run; out.mkdir(parents=True, exist_ok=True); logd = Path("final/logs") / f"train_{a.run}"; logd.mkdir(parents=True, exist_ok=True)
    cls = SubprocVecEnv if a.vec == "subproc" else DummyVecEnv
    venv = VecNormalize(cls([functools.partial(make_train_env, r, a.density, a.horizon, a.seed, mu, sd) for r in range(a.envs)]), norm_obs=False, norm_reward=True, gamma=0.99)
    bc = BEVScalarPolicy(in_channels=1); bc.load_state_dict(ck["model_state"]); bc.eval()
    latest = out / "latest.zip"
    if latest.exists():
        model = BCAnchoredPPO.load(str(latest), env=venv, device="cpu"); model.set_bc_anchor(bc, a.bc_coef); print("resumed at", model.num_timesteps, flush=True)
    else:
        model = build_bc_initialized_ppo(venv, Path(A_CKPT), device="cpu", seed=a.seed, n_steps=a.n_steps, batch_size=a.batch_size, learning_rate=a.lr, n_epochs=a.epochs, target_kl=a.target_kl, bc_loss_coef=a.bc_coef)
        with torch.no_grad(): model.policy.log_std.fill_(a.log_std_init)      # measured (final/results/noise_check.json): std 0.22 (SB3 builder default) -> 0/10 clear episodes survive; 0.08 -> 6/10; 0.03 -> 9/10
    model.set_logger(configure(str(logd), ["stdout", "csv"]))
    (out / "config.json").write_text(json.dumps({"args": vars(a), "initial_checkpoint": A_CKPT, "train_seeds": "7000-7499", "val_seeds": "6500-6502", "val_conds": VAL_CONDS, "torch": torch.__version__,
                                                 "git": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()}, indent=1))
    def set_trainable(m, step):
        """Critic warm-up: for the first --warmup-steps only the value head trains (the imitation policy is untouched while the critic learns to predict returns).  Then the action head + log-std train.
        The shared CNN/MLP encoders stay frozen unless --train-extractor-after >= 0 (they were the source of the r1 collapse: value-loss gradients and noisy advantages reshaped them)."""
        pol = m.policy; head_on = step >= a.warmup_steps; extr_on = a.train_extractor_after >= 0 and step >= a.train_extractor_after
        for p_ in pol.features_extractor.parameters(): p_.requires_grad_(extr_on)
        for mod in (pol.mlp_extractor.policy_net, pol.action_net):
            for p_ in mod.parameters(): p_.requires_grad_(head_on)
        pol.log_std.requires_grad_(head_on)
    set_trainable(model, model.num_timesteps)
    init = [p.detach().clone() for p in model.policy.parameters()]
    from collections import Counter
    epstat = {"c": Counter(), "n": 0, "len": []}
    state = {"best": (-1.0, -1.0), "ref_obs": None, "next_eval": (model.num_timesteps // a.eval_every + 1) * a.eval_every}

    class Cb(BaseCallback):
        def _on_step(self):
            for d, inf in zip(self.locals["dones"], self.locals["infos"]):
                if d and inf.get("outcome"):
                    epstat["c"][(inf["weather"][0], inf["outcome"])] += 1; epstat["n"] += 1
            return True
        def _on_rollout_end(self):
            m = self.model; set_trainable(m, m.num_timesteps)
            with open(out / "train_episodes.jsonl", "a") as fh: fh.write(json.dumps({"timesteps": int(m.num_timesteps), "episodes": epstat["n"], "outcomes_by_weather": {f"{k}/{o}": v for (k, o), v in sorted(epstat["c"].items())}}) + chr(10))
            epstat["c"].clear(); epstat["n"] = 0
            if state["ref_obs"] is None:
                o = m.rollout_buffer.observations; state["ref_obs"] = {k: torch.as_tensor(v.reshape(-1, *v.shape[2:])[::8][:512]) for k, v in o.items()}
            if m.num_timesteps < state["next_eval"]: return
            state["next_eval"] += a.eval_every; t0 = time.time(); m.policy.set_training_mode(False)
            res = validate(m, a.density, a.horizon, mu, sd)
            with torch.no_grad():
                pa = m.policy.get_distribution(state["ref_obs"]).get_actions(deterministic=True); ra = bc(state["ref_obs"]["bev"], state["ref_obs"]["scalar"])
                drift = float((pa - ra).abs().mean()); dist = float(torch.sqrt(sum(((p - q) ** 2).sum() for p, q in zip(m.policy.parameters(), init))))
            rec = {"timesteps": int(m.num_timesteps), "val_success": res["success"], "val_route_completion": res["route_completion"], "val_mean_speed": res["mean_speed"], "per_condition_success": res["per_condition_success"],
                   "action_drift_vs_initial_policy_on_masked_obs": drift, "param_distance_from_init": dist, "val_wall_s": round(time.time() - t0)}
            with open(out / "validation_log.jsonl", "a") as fh: fh.write(json.dumps(rec) + "\n")
            print("VALIDATION", json.dumps(rec), flush=True)
            m.save(str(out / f"ckpt_{m.num_timesteps}.zip")); m.save(str(latest))
            key = (res["success"], res["route_completion"])
            if key > state["best"]: state["best"] = key; m.save(str(out / "best.zip")); (out / "best_info.json").write_text(json.dumps(rec, indent=1))
            m.policy.set_training_mode(True)

    if not (out / "validation_log.jsonl").exists():
        res0 = validate(model, a.density, a.horizon, mu, sd); rec0 = {"timesteps": 0, "val_success": res0["success"], "val_route_completion": res0["route_completion"], "val_mean_speed": res0["mean_speed"], "per_condition_success": res0["per_condition_success"],
                                                                      "note": "initial policy (= frozen imitation policy A on the MASKED BEV) before any PPO update"}
        (out / "validation_log.jsonl").write_text(json.dumps(rec0) + chr(10)); print("VALIDATION", json.dumps(rec0), flush=True)
    t0 = time.time()
    try:
        model.learn(total_timesteps=a.timesteps, callback=Cb(), reset_num_timesteps=False, progress_bar=False)
    finally:
        model.save(str(latest)); venv.close()
    print("done", model.num_timesteps, "wall_s", round(time.time() - t0), flush=True)


if __name__ == "__main__":
    main()

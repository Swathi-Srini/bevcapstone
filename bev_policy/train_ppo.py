"""Fine-tune a BEV BC checkpoint with PPO under randomized camera weather."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import get_schedule_fn

from bev_policy.model import BEVScalarPolicy
from bev_policy.ppo import BEVDrivingEnv, BCAnchoredPPO, build_bc_initialized_ppo
from yolo.yolo_utils import ensure_yolo_model


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bc-checkpoint", type=Path,
                        default=Path("bev_policy/checkpoints/bc_sparse_traffic_5eps.pt"))
    parser.add_argument("--resume-checkpoint", type=Path, default=None,
                        help="Continue an existing BC-anchored PPO checkpoint instead of initializing from BC.")
    parser.add_argument("--output", type=Path,
                        default=Path("bev_policy/checkpoints/ppo_bev_reward_spatial_005_v1"))
    parser.add_argument("--timesteps", type=int, default=100_000)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--traffic-density", type=float, default=0.05)
    parser.add_argument("--weather", choices=("clear", "fog", "rain"), default="clear")
    parser.add_argument("--weather-level", type=float, default=0.8,
                        help="Fixed level, or maximum randomized level.")
    parser.add_argument("--random-weather", action=argparse.BooleanOptionalAction, default=True,
                        help="Randomize clear/fog/rain and intensity each episode (default: enabled).")
    parser.add_argument("--weather-profile", choices=("continuous", "seven-condition"),
                        default="continuous",
                        help="Sample each training episode from a continuous range or the seven paper weather conditions.")
    parser.add_argument("--reward-profile", choices=("prototype", "pdf-metadrive"),
                        default="prototype",
                        help="Use the exploratory reward or the Section 8 PDF weights adapted to MetaDrive.")
    parser.add_argument("--yolo-model", default="yolov8n.pt")
    parser.add_argument("--inference-size", type=int, default=640)
    parser.add_argument("--confidence-threshold", type=float, default=0.4,
                        help="YOLO confidence threshold used while collecting PPO rollouts.")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--n-steps", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--n-epochs", type=int, default=5)
    parser.add_argument("--target-kl", type=float, default=0.01,
                        help="Stop PPO epochs early when updates move too far from the rollout policy.")
    parser.add_argument("--bc-loss-coef", type=float, default=2.0,
                        help="Weight of the action-matching loss to the frozen BC policy.")
    parser.add_argument("--energy-reward-per-kj", type=float, default=0.1,
                        help="Shaped reward weight per kJ of canonical positive mechanical traction work.")
    parser.add_argument("--checkpoint-every", type=int, default=10_000,
                        help="Save intermediate checkpoints every N environment steps; 0 disables.")
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args()
    if args.timesteps < 1 or args.max_steps < 1 or args.n_steps < 2 or args.inference_size < 32:
        raise ValueError("timesteps/max-steps must be positive, n-steps at least 2, and inference size at least 32.")
    if (
        args.batch_size < 1 or args.n_epochs < 1 or args.target_kl <= 0.0
        or args.learning_rate <= 0.0 or args.bc_loss_coef <= 0.0
        or args.energy_reward_per_kj < 0.0 or args.checkpoint_every < 0
        or not 0.0 <= args.weather_level <= 1.0 or args.traffic_density < 0
        or not 0.0 <= args.confidence_threshold <= 1.0
    ):
        raise ValueError(
            "batch size/epochs/target KL/learning rate/BC loss coefficient must be positive, weather level in [0,1], "
            "confidence/weather in [0,1], penalties valid, and traffic non-negative."
        )
    if not args.bc_checkpoint.is_file():
        raise FileNotFoundError(f"BC checkpoint not found: {args.bc_checkpoint}")
    if args.resume_checkpoint is not None and not args.resume_checkpoint.is_file():
        raise FileNotFoundError(f"PPO resume checkpoint not found: {args.resume_checkpoint}")
    device = args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu"
    saved_bc = torch.load(args.bc_checkpoint, map_location="cpu", weights_only=True)
    mean = np.asarray(saved_bc["scalar_mean"], dtype=np.float32)
    std = np.asarray(saved_bc["scalar_std"], dtype=np.float32)
    yolo = ensure_yolo_model(device, args.yolo_model, None, args.confidence_threshold)
    yolo.inference_size = args.inference_size
    weather_conditions = None
    if args.weather_profile == "seven-condition":
        weather_conditions = [
            ("clear", 0.0), ("fog", 0.3), ("fog", 0.6), ("fog", 1.0),
            ("rain", 0.3), ("rain", 0.6), ("rain", 1.0),
        ]
    env = BEVDrivingEnv(
        yolo, mean, std, weather=args.weather, weather_level=args.weather_level,
        random_weather=args.random_weather, traffic_density=args.traffic_density,
        weather_conditions=weather_conditions,
        reward_profile=args.reward_profile,
        max_steps=args.max_steps, render=args.render, seed=args.seed,
        energy_reward_per_kj=args.energy_reward_per_kj,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    log_dir = args.output.parent / (args.output.stem + "_logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    env = Monitor(env, filename=str(log_dir / "monitor.csv"))
    try:
        if args.resume_checkpoint is None:
            model = build_bc_initialized_ppo(
                env, args.bc_checkpoint, device=device, seed=args.seed,
                n_steps=args.n_steps, batch_size=args.batch_size,
                learning_rate=args.learning_rate,
                n_epochs=args.n_epochs, target_kl=args.target_kl,
                bc_loss_coef=args.bc_loss_coef,
            )
        else:
            model = BCAnchoredPPO.load(args.resume_checkpoint, env=env, device=device)
            model.n_epochs = args.n_epochs
            model.target_kl = args.target_kl
            model._bc_loss_coef = float(args.bc_loss_coef)
            model.learning_rate = float(args.learning_rate)
            model.lr_schedule = get_schedule_fn(float(args.learning_rate))
            for group in model.policy.optimizer.param_groups:
                group["lr"] = float(args.learning_rate)
            saved_bc_policy = BEVScalarPolicy(in_channels=1, bev_pool_size=int(saved_bc.get("bev_pool_size", 1)))
            saved_bc_policy.load_state_dict(saved_bc["model_state"])
            model.set_bc_anchor(saved_bc_policy, args.bc_loss_coef)
        checkpoint_callback = None
        if args.checkpoint_every:
            checkpoint_callback = CheckpointCallback(
                save_freq=args.checkpoint_every,
                save_path=str(args.output.parent / (args.output.stem + "_snapshots")),
                name_prefix=args.output.stem,
                save_replay_buffer=False,
                save_vecnormalize=False,
            )
        model.learn(total_timesteps=args.timesteps, callback=checkpoint_callback,
                    progress_bar=False,
                    reset_num_timesteps=args.resume_checkpoint is None)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        model.save(str(args.output))
    finally:
        env.close()

    zip_path = args.output if args.output.suffix == ".zip" else Path(str(args.output) + ".zip")
    metadata = {
        "algorithm": "PPO",
        "initial_bc_checkpoint": str(args.bc_checkpoint),
        "resumed_from_checkpoint": str(args.resume_checkpoint) if args.resume_checkpoint else None,
        "scalar_mean": mean.tolist(),
        "scalar_std": std.tolist(),
        "seed": args.seed,
        "requested_timesteps": args.timesteps,
        "actual_timesteps": model.num_timesteps,
        "requested_additional_timesteps": args.timesteps if args.resume_checkpoint else None,
        "max_steps": args.max_steps,
        "learning_rate": args.learning_rate,
        "n_epochs": args.n_epochs,
        "target_kl": args.target_kl,
        "bc_loss_coef": args.bc_loss_coef,
        "reward_profile": args.reward_profile,
        "reward_function": ("bev_rl.reward.step_reward; PDF Section 8 terms and weights, with acceleration-change jerk, fixed 12 m/s target, and MetaDrive two-channel throttle/brake mapping; geometry is reward-only, not an actor observation."
                            if args.reward_profile == "pdf-metadrive" else
                            "bev_rl.reward.step_reward prototype reward; geometry is reward-only, not an actor observation."),
        "reward_config": env.unwrapped.reward_config.to_dict(),
        "energy_reward": ("PDF coefficient 0.01 per joule applied to canonical positive mechanical traction work from bev_rl.energy.step_work_j using live MetaDrive mass and timestep; flat road, Cd 0.23, A 2.22 m^2, rho 1.225 kg/m^3, Crr 0.01, negative work clipped per step, no regeneration. Estimated mechanical work, not measured battery energy."
                          if args.reward_profile == "pdf-metadrive" else
                          "Canonical bev_rl.energy.step_work_j per step using live MetaDrive vehicle mass and configured decision dt; flat road, Cd 0.23, A 2.22 m^2, rho 1.225 kg/m^3, Crr 0.01, negative work clipped per step, no regeneration. Reward proxy is mechanical traction work, not battery energy."),
        "bc_anchor": "Frozen BC policy action-matching MSE added to PPO actor loss.",
        "traffic_density": args.traffic_density,
        "inference_size": args.inference_size,
        "confidence_threshold": args.confidence_threshold,
        "stereo_scale": 1.0,
        "network": {
            "bev_cnn": "Conv(1,32,5x5,s2) -> Conv(32,64,3x3,s2) -> Conv(64,96,3x3,s2) -> flatten 8x8 map -> FC(6144,128), initialized to reproduce BC average-pool output then free to learn spatial features",
            "scalar_mlp": "FC(6,64) -> FC(64,32)",
            "fusion": "128 BEV + 32 scalar = 160",
            "actor": "FC(160,128) -> FC(128,2) -> tanh; PPO gSDE exploration",
            "critic": "FC(160,128) -> FC(128,1)",
        },
        "action": "[steering, longitudinal throttle/brake], each in [-1,1]",
        "weather": args.weather,
        "weather_level_max": args.weather_level,
        "random_weather": args.random_weather,
        "weather_profile": args.weather_profile,
        "weather_conditions": ([{"weather": w, "level": level} for w, level in weather_conditions]
                              if weather_conditions else None),
        "weather_model": "Depth-dependent camera-weather approximation; vehicle dynamics and road friction unchanged.",
        "checkpoint_every": args.checkpoint_every,
        "feature_architecture": "spatial_bev_v1",
    }
    zip_path.with_suffix(".json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved PPO policy: {zip_path}")
    print(f"Saved normalization and training metadata: {zip_path.with_suffix('.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

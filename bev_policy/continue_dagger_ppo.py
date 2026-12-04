"""Continue a saved DAgger-initialized PPO checkpoint on a selected weather.

Example (heavy-rain fine-tuning):
    python -m bev_policy.continue_dagger_ppo \
        --resume-checkpoint bev_policy/checkpoints/ppo_from_modelB_dagger_v1.zip \
        --weather rain --level 1.0 --timesteps 10000 \
        --output bev_policy/checkpoints/ppo_from_modelB_dagger_rain1_continued

This restores the PPO optimizer/policy state, reattaches the frozen DAgger
anchor, and uses the estimator and DAgger checkpoint recorded in the source
checkpoint metadata. The original checkpoint is not overwritten.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from yolo.yolo_utils import ensure_yolo_model

from bev_policy.dagger_ppo import DaggerAnchoredPPO, DaggerPPOEnv, _load_dagger


PROJECT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume-checkpoint", type=Path, required=True)
    parser.add_argument("--dagger-checkpoint", type=Path,
                        default=PROJECT / "bev_rl/adaptive/results/camera_dagger_severity/e2e_sevB/best.pt")
    parser.add_argument("--sensor-weights", type=Path,
                        default=PROJECT / "bev_rl/adaptive/results/visibility_sensor/weights.json")
    parser.add_argument("--weather", choices=("clear", "fog", "rain"), default="rain")
    parser.add_argument("--level", type=float, default=1.0)
    parser.add_argument("--timesteps", type=int, default=10000,
                        help="Additional PPO timesteps to train from the resumed checkpoint.")
    parser.add_argument("--max-steps", type=int, default=600)
    parser.add_argument("--traffic-density", type=float, default=0.05)
    parser.add_argument("--train-seed-start", type=int, default=10000)
    parser.add_argument("--train-seed-count", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=20261205)
    parser.add_argument("--yolo-model", type=Path, default=PROJECT / "weights/yolov8n.pt")
    parser.add_argument("--inference-size", type=int, default=640)
    parser.add_argument("--confidence-threshold", type=float, default=0.4)
    parser.add_argument("--stereo-scale", type=float, default=1.0)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--torch-threads", type=int, default=2)
    parser.add_argument("--checkpoint-every", type=int, default=5000)
    parser.add_argument("--output", type=Path,
                        default=PROJECT / "bev_policy/checkpoints/ppo_from_modelB_dagger_rain1_continued")
    args = parser.parse_args()

    resume = args.resume_checkpoint.resolve()
    sidecar = resume.with_suffix(".json")
    for path in (resume, sidecar, args.dagger_checkpoint, args.sensor_weights, args.yolo_model):
        if not path.is_file():
            raise FileNotFoundError(path)
    if not 0.0 <= args.level <= 1.0:
        raise ValueError("Weather level must be between 0 and 1.")
    if args.timesteps < 1 or args.max_steps < 1 or args.train_seed_count < 1:
        raise ValueError("Timesteps, max steps, and training seed count must be positive.")
    if args.train_seed_start < 10000 or args.train_seed_start + args.train_seed_count > 30000:
        raise ValueError("Training scenario IDs must stay in the reserved training range 10000-29999.")

    metadata = json.loads(sidecar.read_text(encoding="utf-8"))
    expected_dagger_hash = metadata.get("dagger_sha256")
    actual_dagger_hash = sha256(args.dagger_checkpoint)
    if expected_dagger_hash and expected_dagger_hash != actual_dagger_hash:
        raise ValueError("The supplied DAgger anchor does not match the checkpoint's recorded SHA-256.")
    expected_sensor_hash = metadata.get("sensor_weights_sha256")
    actual_sensor_hash = sha256(args.sensor_weights)
    if expected_sensor_hash and expected_sensor_hash != actual_sensor_hash:
        raise ValueError("The supplied caution estimator does not match the checkpoint's recorded SHA-256.")
    expected_estimator = metadata.get("caution_sensor_weights")
    if expected_estimator and Path(expected_estimator).name != args.sensor_weights.name:
        raise ValueError("Use the same caution estimator recorded in the source checkpoint metadata.")

    out = args.output if args.output.suffix != ".zip" else args.output.with_suffix("")
    out = out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    monitor_path = out.parent / f"{out.name}_monitor.csv"
    snapshots_path = out.parent / f"{out.name}_snapshots"
    if out.with_suffix(".zip").exists() or monitor_path.exists() or snapshots_path.exists():
        raise FileExistsError("Output checkpoint/log path already exists; choose a new --output path.")

    torch.set_num_threads(args.torch_threads)
    dagger, scalar_mean, scalar_std, _ = _load_dagger(args.dagger_checkpoint)
    yolo = ensure_yolo_model(args.device, str(args.yolo_model), None, args.confidence_threshold)
    yolo.inference_size = args.inference_size
    env = DaggerPPOEnv(
        yolo, scalar_mean, scalar_std,
        weather_conditions=((args.weather, args.level),),
        max_steps=args.max_steps, traffic_density=args.traffic_density,
        sensor_path=args.sensor_weights, start_seed=args.train_seed_start,
        num_scenarios=args.train_seed_count, stereo_scale=args.stereo_scale,
        training_seed_range=(args.train_seed_start, args.train_seed_start + args.train_seed_count),
        seed=args.seed,
    )
    monitored = Monitor(env, filename=str(monitor_path))
    model = None
    try:
        model = DaggerAnchoredPPO.load(str(resume), env=monitored, device=args.device)
        anchor = dagger.to(model.device).eval()
        anchor_coef = float(metadata.get("dagger_anchor_coef", 5.0))
        model.set_bc_anchor(anchor, anchor_coef)
        callback = CheckpointCallback(
            save_freq=args.checkpoint_every,
            save_path=str(snapshots_path),
            name_prefix=out.name,
            save_replay_buffer=False,
            save_vecnormalize=False,
        ) if args.checkpoint_every > 0 else None
        start_timesteps = int(model.num_timesteps)
        model.learn(total_timesteps=args.timesteps, callback=callback,
                    reset_num_timesteps=False, progress_bar=False)
        model.save(str(out))
        result = dict(metadata)
        result.update({
            "continued_from": str(resume),
            "continued_from_sha256": sha256(resume),
            "continued_at_ppo_timesteps": start_timesteps,
            "additional_timesteps": args.timesteps,
            "total_ppo_timesteps": int(model.num_timesteps),
            "weather_conditions_added": [[args.weather, args.level]],
            "continuation_seed": args.seed,
            "continuation_training_scenario_seed_range": [
                args.train_seed_start, args.train_seed_start + args.train_seed_count - 1
            ],
            "dagger_checkpoint": str(args.dagger_checkpoint),
            "dagger_sha256": actual_dagger_hash,
            "caution_sensor_weights": str(args.sensor_weights),
            "sensor_weights_sha256": actual_sensor_hash,
            "traffic_density": args.traffic_density,
            "max_steps": args.max_steps,
            "inference_size": args.inference_size,
            "confidence_threshold": args.confidence_threshold,
            "stereo_scale": args.stereo_scale,
        })
        out.with_suffix(".json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"Saved continued PPO checkpoint: {out.with_suffix('.zip')}", flush=True)
        print(f"Saved continuation metadata: {out.with_suffix('.json')}", flush=True)
    finally:
        if model is not None:
            del model
        env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""PPO-noCaution: the RL counterpart of the BC baselines. The policy has NO caution input.

Observation: exactly the camera-BEV observation of ``bev_policy.dagger_ppo`` (CameraGridBuilder
corrections + HD-map overlay, six ego values with lateral/heading/curvature zeroed), without caution.
No caution estimator is constructed or called anywhere in this module.

Initial and anchor policy: BEVScalarPolicy(weather_dim=0) behaviour-cloned from clear-weather IDM
demonstrations (seeds 300-304, no traffic) recorded on that same observation. The older
bc_clear_fixedcam_5eps.pt is NOT used: it was trained on a different BEV (see README_nocaution.md).

Reward: the rs001 reward, except that the target speed uses the simulator's TRUE weather level
(training only; the policy never sees it) in place of the estimated caution.

    python -m bev_policy.dagger_ppo_nocaution collect
    python -m bev_policy.train_bc --data-dir bev_policy/data/clear_5eps_camerabev --checkpoint bev_policy/checkpoints/bc_clear_camerabev_5eps.pt --bev-pool-size 1 --seed 2026
    python -m bev_policy.dagger_ppo_nocaution train
    python -m bev_policy.dagger_ppo_nocaution evaluate --checkpoint ...zip --output-dir ... --conditions clear:0
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from torch import nn

from bev_policy.dagger_ppo import (
    EPISODES_RAW_COLUMNS, KEEP_SCALARS, PAPER_WEATHER, ScaledReward,
    _episode, _episode_raw_row, _sha256, _wilson,
)
from bev_policy.model import BEVScalarPolicy
from bev_policy.perception import run_perception
from bev_policy.ppo import BCAnchoredPPO, BEVDrivingEnv, BEVFusionFeatures
from bev_policy.runtime import make_env
from bev_state import BEVStateAssembler
from bev_state.camera_grid_builder import CameraGridBuilder
from manual_drive_stereo_yolo_weather import CAMERA_RIGS, frame_from_sensor

PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = Path("bev_policy/data/clear_5eps_camerabev")
DEFAULT_BC = Path("bev_policy/checkpoints/bc_clear_camerabev_5eps.pt")
DEFAULT_OUTPUT = Path("bev_policy/checkpoints/ppo_nocaution_rs001")
DEMO_SEEDS = (300, 301, 302, 303, 304)


def camera_state(simulator, info, assembler, builder, yolo, weather, level, rng, stereo_scale):
    """Model B's camera observation (state with corrected camera BEV), plus detections and depth."""
    frames = {name: frame_from_sensor(simulator, name) for name in CAMERA_RIGS}
    conditioned, detections, horizon, depth = run_perception(
        frames, yolo, weather, level, rng, stereo_matcher=assembler.matcher,
        stereo_scale=stereo_scale, return_depth=True,
    )
    state = assembler.assemble(
        env=simulator, info=info, detections_by_camera=detections,
        frames=conditioned, visibility_range_m=None, front_depth_map=depth,
    )
    grid = builder.build(state.objects, simulator)
    state = type(state)(grid, state.scalar_state, state.objects, state.frames, state.front_depth)
    return state, detections, horizon, depth


def set_dry_friction(simulator) -> None:
    for wheel in simulator.agent.system.getWheels():
        wheel.setFrictionSlip(0.9)


class NoCautionEnv(BEVDrivingEnv):
    """Camera environment whose observation is only {"bev", "scalar"}."""

    def __init__(self, yolo_model: Any, scalar_mean, scalar_std, *, weather="clear",
                 weather_level=0.0, weather_conditions=None, max_steps=600, traffic_density=0.05,
                 start_seed=10, num_scenarios=50000, stereo_scale=1.0,
                 training_seed_range: tuple[int, int] | None = None, seed=0):
        self.training_seed_range = training_seed_range
        self.training_rng = np.random.default_rng(seed)
        self.stereo_scale = float(stereo_scale)
        # Read by BEVDrivingEnv.step for the reward's target speed only; never observed.
        self.caution_value = 0.0
        self.policy_caution_value = 0.0
        self.caution_sensor = None
        super().__init__(
            yolo_model, scalar_mean, scalar_std, weather=weather, weather_level=weather_level,
            random_weather=False, weather_conditions=weather_conditions,
            reward_profile="dagger-adaptive", traffic_density=traffic_density,
            max_steps=max_steps, seed=seed, start_seed=start_seed, num_scenarios=num_scenarios,
        )
        self.builder = CameraGridBuilder(self.assembler)
        self.last_detections: dict[str, list[dict]] = {}
        self.last_depth = None

    def reset(self, *, seed=None, options=None):
        if self.training_seed_range is not None:
            low, high = self.training_seed_range
            source = int(seed) if seed is not None else int(self.training_rng.integers(high - low))
            seed = low + ((source - low) % (high - low))
        obs, info = super().reset(seed=seed, options=options)
        self.caution_value = 0.0 if self.episode_weather == "clear" else float(self.episode_level)
        set_dry_friction(self.simulator)
        return obs, info

    def _observation(self, info: dict[str, Any]) -> dict[str, np.ndarray]:
        state, detections, self.visibility_horizon, depth = camera_state(
            self.simulator, info, self.assembler, self.builder, self.yolo_model,
            self.episode_weather, self.episode_level, self.weather_rng, self.stereo_scale,
        )
        self.current_state = state
        self.last_detections = detections
        self.last_depth = depth
        scalar = ((state.scalar_state - self.scalar_mean) / self.scalar_std) * KEEP_SCALARS
        return {"bev": state.bev_grid[None].astype(np.float32, copy=False),
                "scalar": scalar.astype(np.float32, copy=False)}


def load_bc(path: Path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if (int(saved.get("in_channels", -1)) != 1 or int(saved.get("weather_dim", -1)) != 0
            or int(saved.get("bev_pool_size", 1)) != 1):
        raise ValueError("Expected a BC checkpoint with one BEV channel, no caution/weather input, pool size 1.")
    model = BEVScalarPolicy(1, 6, 0, bev_pool_size=1)
    model.load_state_dict(saved["model_state"], strict=True)
    model.eval()
    mean = np.asarray(saved["scalar_mean"], np.float32)
    std = np.maximum(np.asarray(saved["scalar_std"], np.float32), 1e-3)
    return model, mean, std, saved


def actor_actions(model, observations):
    features = model.policy.features_extractor(observations)
    latent_pi, _ = model.policy.mlp_extractor(features)
    return torch.tanh(model.policy.action_net(latent_pi))


POLICY_KWARGS = {
    "features_extractor_class": BEVFusionFeatures,
    "features_extractor_kwargs": {"features_dim": 160, "bev_pool_size": 1, "bev_spatial": True},
    "net_arch": {"pi": [128], "vf": [128]},
    "activation_fn": nn.ReLU,
    "squash_output": True,
}


def build_model(env, bc: BEVScalarPolicy, *, seed=20261219, device="cpu", learning_rate=1e-5,
                n_steps=512, batch_size=64, n_epochs=2, target_kl=0.005, anchor_coef=10.0,
                vf_coef=0.5) -> BCAnchoredPPO:
    model = BCAnchoredPPO(
        "MultiInputPolicy", env, learning_rate=learning_rate, n_steps=n_steps,
        batch_size=min(batch_size, n_steps), n_epochs=n_epochs, target_kl=target_kl,
        vf_coef=vf_coef, use_sde=True, sde_sample_freq=4, seed=seed, device=device,
        policy_kwargs=POLICY_KWARGS, verbose=1,
    )
    fe = model.policy.features_extractor
    for i in (0, 2, 4):
        fe.bev_encoder[i].load_state_dict(bc.bev_encoder[i].state_dict())
    with torch.no_grad():
        # 8x8 projection that initially equals BC's global average followed by its linear layer.
        fe.bev_encoder[7].weight.copy_(
            bc.bev_encoder[8].weight[:, :, None].expand(-1, -1, 64).reshape(128, -1) / 64.0)
        fe.bev_encoder[7].bias.copy_(bc.bev_encoder[8].bias)
    fe.scalar_encoder.load_state_dict(bc.scalar_encoder.state_dict())
    model.policy.mlp_extractor.policy_net[0].load_state_dict(bc.action_head[0].state_dict())
    model.policy.action_net.load_state_dict(bc.action_head[2].state_dict())
    with torch.no_grad():
        model.policy.log_std.fill_(-2.3)  # same exploration scale as rs001
    anchor = BEVScalarPolicy(1, 6, 0, bev_pool_size=1)
    anchor.load_state_dict(bc.state_dict())
    model.set_bc_anchor(anchor, anchor_coef)
    return model


def load_checkpoint(path: Path, device="cpu"):
    return BCAnchoredPPO.load(str(path), device=device,
                              custom_objects={"policy_kwargs": POLICY_KWARGS, "use_sde": True})


def _yolo(args):
    from yolo.yolo_utils import ensure_yolo_model
    torch.set_num_threads(args.torch_threads)
    yolo = ensure_yolo_model(args.device, args.yolo_model, None, args.confidence_threshold)
    yolo.inference_size = args.inference_size
    return yolo


def collect(args) -> int:
    """Clear-weather IDM demonstrations on the camera BEV. Masked ego values are stored as zero."""
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if any(args.output_dir.glob("seed_*.npz")):
        raise FileExistsError(f"{args.output_dir} already holds demonstrations; refusing to overwrite.")
    yolo = _yolo(args)
    env = make_env(use_idm=True, render=False, traffic_density=0.0, horizon=args.max_steps)
    assembler = BEVStateAssembler()
    builder = CameraGridBuilder(assembler)
    try:
        for seed in DEMO_SEEDS:
            _, info = env.reset(seed=seed)
            set_dry_friction(env)
            assembler.mount_if_needed(env, force=True)
            rng = np.random.default_rng(seed)
            bevs, scalars, actions = [], [], []
            for _ in range(args.max_steps):
                state, *_ = camera_state(env, info, assembler, builder, yolo, "clear", 0.0, rng, 1.0)
                _, _, terminated, truncated, info = env.step([0.0, 0.0])
                bevs.append(state.bev_grid)
                scalars.append(state.scalar_state * KEEP_SCALARS)
                actions.append(np.clip(np.asarray(env.agent.current_action, np.float32), -1.0, 1.0))
                if terminated or truncated:
                    break
            if not info.get("arrive_dest"):
                raise RuntimeError(f"Demonstration seed {seed} did not arrive; not substituting another seed.")
            np.savez_compressed(
                args.output_dir / f"seed_{seed:05d}.npz", bev=np.stack(bevs), scalar=np.stack(scalars),
                action=np.stack(actions), metadata_json=np.asarray(json.dumps({
                    "seed": seed, "expert": "MetaDrive_IDMPolicy", "traffic_density": 0.0,
                    "weather": "clear", "observation": "dagger_ppo camera BEV; ego values 2-4 zeroed"})))
            print(f"saved seed {seed}: {len(actions)} samples", flush=True)
    finally:
        env.close()
    return 0


def parse_conditions(text: str):
    if text == "paper":
        return PAPER_WEATHER
    return tuple((part.split(":")[0], float(part.split(":")[1])) for part in text.split(";"))


def train(args) -> int:
    zip_path = args.output.parent / (args.output.name + ".zip")
    monitor_path = args.output.parent / (args.output.name + "_monitor.csv")
    for path in (zip_path, monitor_path):
        if path.exists():
            raise FileExistsError(f"{path} exists; refusing to overwrite.")
    bc, mean, std, saved = load_bc(args.bc_checkpoint)
    init_name = "no-caution camera DAgger" if "round" in saved else "camera-BEV BC"
    yolo = _yolo(args)
    conditions = parse_conditions(args.conditions)
    env = NoCautionEnv(
        yolo, mean, std, max_steps=args.max_steps, traffic_density=args.traffic_density,
        weather_conditions=conditions, start_seed=args.train_seed_start,
        num_scenarios=args.train_seed_count, stereo_scale=args.stereo_scale,
        training_seed_range=(args.train_seed_start, args.train_seed_start + args.train_seed_count),
        seed=args.seed,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    monitored = Monitor(env, filename=str(monitor_path))
    model = build_model(
        ScaledReward(monitored, args.reward_scale), bc, seed=args.seed, device=args.device,
        learning_rate=args.learning_rate, n_steps=args.n_steps, batch_size=args.batch_size,
        n_epochs=args.n_epochs, target_kl=args.target_kl, anchor_coef=args.anchor_coef,
        vf_coef=args.vf_coef,
    )
    callback = CheckpointCallback(
        save_freq=args.checkpoint_every,
        save_path=str(args.output.parent / (args.output.name + "_snapshots")),
        name_prefix=args.output.name,
    ) if args.checkpoint_every > 0 else None
    try:
        model.learn(total_timesteps=args.timesteps, callback=callback, progress_bar=False)
        model.save(str(zip_path))
    finally:
        env.close()
    metadata = {
        "algorithm": f"PPO initialized from {init_name} and anchored to its frozen actions; no caution input",
        "bc_checkpoint": args.bc_checkpoint.as_posix(), "bc_sha256": _sha256(args.bc_checkpoint),
        "checkpoint_sha256": _sha256(zip_path),
        "scalar_mean": mean.tolist(), "scalar_std": std.tolist(), "scalar_mask": KEEP_SCALARS.tolist(),
        "timesteps": args.timesteps, "seed": args.seed, "traffic_density": args.traffic_density,
        "max_steps": args.max_steps,
        "train_scenario_seed_range": [args.train_seed_start, args.train_seed_start + args.train_seed_count - 1],
        "weather_conditions": [list(c) for c in conditions],
        "inference_size": args.inference_size, "confidence_threshold": args.confidence_threshold,
        "stereo_scale": args.stereo_scale,
        "bev": "CameraGridBuilder corrections + HD-map overlay; camera detections and stereo only for objects",
        "caution_input": "none", "caution_estimator": "none",
        "reward": "rs001 reward; target speed from the TRUE weather level (training only, not observed)",
        "reward_scale": args.reward_scale, "vf_coef": args.vf_coef, "learning_rate": args.learning_rate,
        "n_steps": args.n_steps, "batch_size": args.batch_size, "n_epochs": args.n_epochs,
        "target_kl": args.target_kl, "bc_anchor_coef": args.anchor_coef,
    }
    zip_path.with_suffix(".json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved PPO-noCaution: {zip_path}\nSHA-256: {metadata['checkpoint_sha256']}")
    return 0


BLANK_FIELDS = ("mean_caution", "mean_policy_caution", "est_class_mode", "est_frac_clear", "est_frac_fog",
                "est_frac_rain", "est_mean_c", "est_max_c", "est_mean_fog_sev", "est_mean_rain_sev")


def evaluate(args) -> int:
    """Same files and columns as ``dagger_ppo evaluate``; caution/estimator columns are left blank."""
    meta = json.loads(args.checkpoint.with_suffix(".json").read_text(encoding="utf-8"))
    mean = np.asarray(meta["scalar_mean"], np.float32)
    std = np.asarray(meta["scalar_std"], np.float32)
    checkpoint_sha256 = _sha256(args.checkpoint)
    if meta.get("checkpoint_sha256") not in (None, checkpoint_sha256):
        raise RuntimeError("Checkpoint SHA-256 does not match its .json; pull the branch again.")
    yolo = _yolo(args)
    policy = load_checkpoint(args.checkpoint, args.device)
    conditions = parse_conditions(args.conditions)
    model_name = "PPO_noCaution"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    episode_dir = args.output_dir / "episodes"
    episode_dir.mkdir(exist_ok=True)
    csv_path = args.output_dir / "episodes_raw.csv"

    def append(raw):
        with csv_path.open("a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=EPISODES_RAW_COLUMNS, extrasaction="ignore").writerow(raw)

    if not csv_path.exists():
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=EPISODES_RAW_COLUMNS).writeheader()
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        csv_keys = {r["key"] for r in csv.DictReader(f)}
    rows, completed = [], set()
    for json_path in sorted(episode_dir.glob("*.json")):  # resume
        saved = json.loads(json_path.read_text(encoding="utf-8"))
        if saved["metrics"].get("checkpoint_sha256") != checkpoint_sha256:
            raise RuntimeError(f"{args.output_dir} holds results from another checkpoint.")
        rows.append(saved["metrics"])
        completed.add(saved["key"])
        if saved["key"] not in csv_keys:
            append(saved["raw"])

    try:
        git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT, text=True).strip()
    except Exception:
        git_commit = None
    (args.output_dir / "evaluation_manifest.json").write_text(json.dumps({
        "model": model_name, "policy_type": "ppo", "checkpoint": args.checkpoint.as_posix(),
        "checkpoint_sha256": checkpoint_sha256, "caution_estimator": None, "caution_mode": "none",
        "code_commit": git_commit, "conditions": [list(c) for c in conditions],
        "seed_start": args.seed_start, "episodes_per_condition": args.episodes,
        "seed_set_status": "32000-32049 was previously inspected in earlier PPO evaluations; exploratory, not a blind holdout",
        "traffic_density": args.traffic_density, "max_steps": args.max_steps, "yolo_model": args.yolo_model,
        "inference_size": args.inference_size, "confidence_threshold": args.confidence_threshold,
        "stereo_scale": args.stereo_scale,
        "weather_rng": "same BEVDrivingEnv protocol used in PPO training; default_rng(scenario seed + 20261112)",
        "min_gap_m": "unavailable in this evaluator; left blank",
    }, indent=2), encoding="utf-8")

    for weather, level in conditions:
        env = NoCautionEnv(
            yolo, mean, std, weather=weather, weather_level=level, max_steps=args.max_steps,
            traffic_density=args.traffic_density, start_seed=args.seed_start,
            num_scenarios=args.episodes, stereo_scale=args.stereo_scale,
        )
        try:
            for seed in range(args.seed_start, args.seed_start + args.episodes):
                key = f"{model_name}__{weather}_{level}__s{seed}"
                if key in completed:
                    continue
                start_utc = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
                metrics = _episode(env, policy, model_name, seed, (weather, level), False)
                end_utc = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
                metrics.update(dict.fromkeys(BLANK_FIELDS))
                raw = _episode_raw_row(metrics, seed, weather, level, model_name, start_utc, end_utc, key)
                record = {**metrics, "key": key, "start_utc": start_utc, "end_utc": end_utc,
                          "checkpoint_sha256": checkpoint_sha256}
                json_path = episode_dir / f"{key}.json"
                tmp = episode_dir / f"{key}.json.tmp"
                tmp.write_text(json.dumps({"key": key, "metrics": record, "raw": raw}, indent=2), encoding="utf-8")
                tmp.replace(json_path)
                append(raw)
                rows.append(record)
                completed.add(key)
                print(f"Completed {weather}:{level:g} seed={seed} outcome={record['outcome']} "
                      f"steps={record['steps']} runtime_s={record['wall_time_s']:.1f} "
                      f"({len(completed)} rows)", flush=True)
        finally:
            env.close()

    summary = []
    for weather, level in conditions:
        cell = [r for r in rows if r["weather"] == weather and r["weather_level"] == level]
        n = len(cell)
        success = sum(r["outcome"] == "success" for r in cell)
        lo, hi = _wilson(success, n)
        good = [r["estimated_wh_per_km"] for r in cell if r["outcome"] == "success"]
        depth = [r["mean_front_stereo_valid_fraction"] for r in cell
                 if r["mean_front_stereo_valid_fraction"] is not None]

        def average(key):
            return float(np.mean([r[key] for r in cell])) if cell else None

        summary.append({
            "model": model_name, "weather": weather, "intensity": level, "episodes": n,
            "successes": success, "success_rate": success / n if n else None,
            "wilson95_low": lo, "wilson95_high": hi,
            "crashes": sum(r["outcome"] == "crash" for r in cell),
            "off_road": sum(r["outcome"] == "off_road" for r in cell),
            "timeouts": sum(r["outcome"] == "timeout" for r in cell),
            "mean_route_completion": average("route_completion"),
            "mean_speed_mps": average("mean_speed_mps"),
            "mean_hard_braking_events": average("hard_braking_events"),
            "mean_estimated_wh_per_km": float(np.nanmean([r["estimated_wh_per_km"] for r in cell])) if cell else None,
            "successful_wh_per_km_n": int(sum(np.isfinite(v) for v in good)),
            "successful_mean_estimated_wh_per_km": float(np.nanmean(good)) if good else None,
            "mean_front_depth_valid_fraction": float(np.mean(depth)) if depth else None,
            "mean_caution": None, "v4_reference_mean_caution": None,
        })
    summary_path = args.output_dir / "condition_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    for row in summary:
        print("Condition aggregate: " + json.dumps(row), flush=True)
    return 0


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    co = sub.add_parser("collect")
    co.add_argument("--output-dir", type=Path, default=DEFAULT_DATA)
    co.add_argument("--max-steps", type=int, default=800)
    tr = sub.add_parser("train")
    tr.add_argument("--bc-checkpoint", type=Path, default=DEFAULT_BC)
    tr.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    tr.add_argument("--conditions", default="paper")
    tr.add_argument("--timesteps", type=int, default=20000)
    tr.add_argument("--max-steps", type=int, default=600)
    tr.add_argument("--seed", type=int, default=20261219)
    tr.add_argument("--traffic-density", type=float, default=0.05)
    tr.add_argument("--train-seed-start", type=int, default=10000)
    tr.add_argument("--train-seed-count", type=int, default=20000)
    tr.add_argument("--learning-rate", type=float, default=1e-5)
    tr.add_argument("--n-steps", type=int, default=512)
    tr.add_argument("--batch-size", type=int, default=64)
    tr.add_argument("--n-epochs", type=int, default=2)
    tr.add_argument("--target-kl", type=float, default=0.005)
    tr.add_argument("--anchor-coef", type=float, default=10.0)
    tr.add_argument("--checkpoint-every", type=int, default=5000)
    tr.add_argument("--reward-scale", type=float, default=0.01)
    tr.add_argument("--vf-coef", type=float, default=0.5)
    ev = sub.add_parser("evaluate")
    ev.add_argument("--checkpoint", type=Path, required=True)
    ev.add_argument("--output-dir", type=Path, required=True)
    ev.add_argument("--conditions", default="paper")
    ev.add_argument("--seed-start", type=int, default=32000)
    ev.add_argument("--episodes", type=int, default=50)
    ev.add_argument("--max-steps", type=int, default=1600)
    ev.add_argument("--traffic-density", type=float, default=0.05)
    for p in (co, tr, ev):
        p.add_argument("--yolo-model", default="weights/yolov8n.pt")
        p.add_argument("--inference-size", type=int, default=640)
        p.add_argument("--confidence-threshold", type=float, default=0.4)
        p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
        p.add_argument("--torch-threads", type=int, default=2)
    for p in (tr, ev):
        p.add_argument("--stereo-scale", type=float, default=1.0)
    return parser


def main() -> int:
    args = _parser().parse_args()
    if args.command == "collect":
        return collect(args)
    if args.command == "train":
        if args.train_seed_start < 10000 or args.train_seed_start + args.train_seed_count > 30000:
            raise ValueError("PPO training scenario IDs must stay in the reserved training range 10000-29999.")
        return train(args)
    if args.seed_start < 30000 and args.seed_start + args.episodes > 10000:
        raise ValueError("Evaluation seeds overlap the reserved PPO training scenario range 10000-29999.")
    return evaluate(args)


if __name__ == "__main__":
    raise SystemExit(main())

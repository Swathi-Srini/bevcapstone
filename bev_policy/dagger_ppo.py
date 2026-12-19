"""Conservative PPO fine-tuning from the camera DAgger Model B policy.

This path preserves Model B's observation contract: corrected camera BEV with
HD-map overlay, normalized/masked six-value ego state, and the camera-estimated
caution scalar. It uses the same live camera weather/YOLO/stereo path for both
training and evaluation. Training scenario IDs are disjoint from 32000-32049;
that evaluation seed set was previously inspected and is not a blind holdout.

Train:
    python -m bev_policy.dagger_ppo train --timesteps 20000

Evaluate a locked checkpoint against its DAgger initializer:
    python -m bev_policy.dagger_ppo evaluate --checkpoint ...zip --seed-start 32000 --episodes 50
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from torch import nn
from torch.nn import functional as F

from bev_policy.model import BEVScalarPolicy
from bev_policy.ppo import BEVDrivingEnv, BCAnchoredPPO
from bev_rl.adaptive.visibility_sensor import VisibilitySensor
from bev_rl.adaptive.severity_estimator import SeverityEstimator, predict_frames
from bev_rl.energy import trace_energy
from bev_rl.telemetry import read_telemetry
from bev_state.camera_grid_builder import CameraGridBuilder
from manual_drive_stereo_yolo_weather import CAMERA_RIGS, frame_from_sensor


PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_DAGGER = PROJECT / "bev_rl/adaptive/results/camera_dagger_severity/e2e_sevB/best.pt"
DEFAULT_SENSOR = PROJECT / "bev_rl/adaptive/results/visibility_sensor/weights.json"
DEFAULT_V4_SENSOR = PROJECT / "final/estimator_refit_new_weather_2026-11-27/estimator_new_weather_v4.json"
V4_SENSOR_SHA256 = "4d61d82dc0344f615b8f7c9eb3e47e389382571193465df6caf7f363b83b2435"
KEEP_SCALARS = np.array([1, 1, 0, 0, 0, 1], dtype=np.float32)
PAPER_WEATHER = (("clear", 0.0), ("fog", 0.3), ("fog", 0.6), ("fog", 1.0),
                 ("rain", 0.3), ("rain", 0.6), ("rain", 1.0))
EPISODES_RAW_COLUMNS = (
    "model", "weather", "severity", "seed", "outcome", "success", "collision",
    "off_road", "timeout", "route_completion", "steps", "duration_s", "mean_speed",
    "max_speed", "hard_brake_steps", "hard_brake_events", "energy_wh", "distance_m",
    "wh_per_km", "min_gap_m", "mean_c_hat", "est_class_mode", "est_frac_clear",
    "est_frac_fog", "est_frac_rain", "est_mean_c", "est_max_c", "est_mean_fog_sev",
    "est_mean_rain_sev", "start_utc", "end_utc", "runtime_s", "attempt", "key",
    "estimator_path", "estimator_sha256",
)


class DaggerPPOEnv(BEVDrivingEnv):
    """Camera observation environment matching the caution-conditioned DAgger input."""

    def __init__(self, yolo_model: Any, scalar_mean, scalar_std, *, weather="clear",
                 weather_level=0.0, weather_conditions=None, max_steps=600, traffic_density=0.05,
                 sensor_path=DEFAULT_SENSOR, start_seed=10, num_scenarios=50000,
                 stereo_scale=0.5, training_seed_range: tuple[int, int] | None = None,
                 seed=0, caution_input_enabled=True, estimator_type="visibility_sensor",
                 caution_source="estimated", caution_noise_std=0.0):
        if caution_source not in ("estimated", "oracle", "noisy"):
            raise ValueError(f"Unknown caution source: {caution_source}")
        self.caution_source = caution_source
        self.caution_noise_std = float(caution_noise_std)
        self.true_severity = 0.0 if weather == "clear" else float(weather_level)
        self.noise_rng = np.random.default_rng(0)
        self.training_seed_range = training_seed_range
        self.training_rng = np.random.default_rng(seed)
        if estimator_type == "v4_threshold":
            self.caution_sensor = ThresholdEstimator(sensor_path)
        elif estimator_type == "visibility_sensor":
            self.caution_sensor = VisibilitySensor(sensor_path)
        else:
            raise ValueError(f"Unknown caution estimator: {estimator_type}")
        self.estimator_type = estimator_type
        self.caution_value = 0.0
        self.policy_caution_value = 0.0
        self.caution_input_enabled = bool(caution_input_enabled)
        self.stereo_scale = float(stereo_scale)
        super().__init__(
            yolo_model, scalar_mean, scalar_std, weather=weather,
            weather_level=weather_level, random_weather=False,
            weather_conditions=weather_conditions,
            reward_profile="dagger-adaptive", traffic_density=traffic_density,
            max_steps=max_steps, seed=seed, start_seed=start_seed,
            num_scenarios=num_scenarios,
        )
        self.builder = CameraGridBuilder(self.assembler)
        self.last_detections: dict[str, list[dict]] = {}
        self.last_depth = None
        self.observation_space = gym.spaces.Dict({
            "bev": gym.spaces.Box(-1.0, 1.0, shape=(1, 64, 64), dtype=np.float32),
            "scalar": gym.spaces.Box(-np.inf, np.inf, shape=(6,), dtype=np.float32),
            "caution": gym.spaces.Box(0.0, 1.0, shape=(1,), dtype=np.float32),
        })

    def reset(self, *, seed=None, options=None):
        # During PPO rollouts, map SB3's RNG seeds into a training-only scenario
        # interval. Explicit evaluation seeds are untouched when this is None.
        if self.training_seed_range is not None:
            low, high = self.training_seed_range
            source = int(seed) if seed is not None else int(self.training_rng.integers(high - low))
            seed = low + ((source - low) % (high - low))
        self.caution_sensor.reset()
        self.caution_value = 0.0
        if seed is not None:
            self.noise_rng = np.random.default_rng(int(seed) + 777)
        obs, info = super().reset(seed=seed, options=options)
        # Match the Model B camera DAgger environment's fixed dry-road friction.
        for wheel in self.simulator.agent.system.getWheels():
            wheel.setFrictionSlip(0.9)
        return obs, info

    def _observation(self, info: dict[str, Any]) -> dict[str, np.ndarray]:
        frames = {name: frame_from_sensor(self.simulator, name) for name in CAMERA_RIGS}
        conditioned, detections, self.visibility_horizon, front_depth = self._perception(frames)
        self.caution_value = float(self.caution_sensor.update(conditioned["front_left_camera"]))
        policy_caution = self.caution_value if self.caution_input_enabled else 0.0
        if self.caution_input_enabled and self.caution_source == "oracle":
            policy_caution = self.true_severity  # true severity replaces the image estimate
        elif self.caution_input_enabled and self.caution_source == "noisy":
            policy_caution = float(np.clip(
                self.caution_value + self.noise_rng.normal(0.0, self.caution_noise_std), 0.0, 1.0))
        self.policy_caution_value = float(policy_caution)
        state = self.assembler.assemble(
            env=self.simulator, info=info, detections_by_camera=detections,
            frames=conditioned, visibility_range_m=None, front_depth_map=front_depth,
        )
        # Model B DAgger used its calibrated camera footprints and HD-map layer.
        grid = self.builder.build(state.objects, self.simulator)
        state = type(state)(grid, state.scalar_state, state.objects, state.frames, state.front_depth)
        self.current_state = state
        self.last_detections = detections
        self.last_depth = front_depth
        scalar = ((state.scalar_state - self.scalar_mean) / self.scalar_std) * KEEP_SCALARS
        return {
            "bev": state.bev_grid[None].astype(np.float32, copy=False),
            "scalar": scalar.astype(np.float32, copy=False),
            "caution": np.array([policy_caution], dtype=np.float32),
        }

    def _perception(self, frames):
        from bev_policy.perception import run_perception
        return run_perception(
            frames, self.yolo_model, self.episode_weather, self.episode_level,
            self.weather_rng, stereo_matcher=self.assembler.matcher,
            stereo_scale=self.stereo_scale,
            return_depth=True,
        )


class ThresholdEstimator(SeverityEstimator):
    # Copied unchanged from final/estimator_refit_new_weather_2026-11-27/run_eval_modelB_refit4_estimator.py.
    TAU = 0.5
    def update(self, frame):
        from bev_rl.adaptive.visibility_sensor import features
        from bev_rl.adaptive.severity_estimator import predict_frames
        P, L = predict_frames(self.M, features(frame)[None])
        self.p = P[0] if self.p is None else (1 - self.ap) * self.p + self.ap * P[0]
        self.kind_hat = 1 if self.p[1] > self.TAU else (2 if self.p[2] > self.TAU else 0)
        self.c_frame = float(L[0, self.kind_hat]) if self.kind_hat else 0.0
        self.c = self.c_frame if self.c is None else (1 - self.ac) * self.c + self.ac * self.c_frame
        return float(self.c)


class ScaledReward(gym.RewardWrapper):
    """Scale rewards seen by PPO only; Monitor sits inside and keeps logging raw returns."""

    def __init__(self, env, scale: float):
        super().__init__(env)
        self.scale = float(scale)

    def reward(self, reward):
        return reward * self.scale


class DaggerFusionFeatures(BaseFeaturesExtractor):
    """PPO extractor with dimensions matching the DAgger policy (128+32+16)."""

    def __init__(self, observation_space: gym.spaces.Dict):
        super().__init__(observation_space, features_dim=176)
        channels = int(observation_space["bev"].shape[0])
        scalar_dim = int(observation_space["scalar"].shape[0])
        caution_dim = int(observation_space["caution"].shape[0])
        self.bev_encoder = nn.Sequential(
            nn.Conv2d(channels, 32, 5, 2, 2), nn.ReLU(),
            nn.Conv2d(32, 64, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(64, 96, 3, 2, 1), nn.ReLU(),
            nn.Flatten(), nn.Linear(96 * 8 * 8, 128), nn.ReLU(),
        )
        self.scalar_encoder = nn.Sequential(
            nn.Linear(scalar_dim, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(),
        )
        self.caution_encoder = nn.Sequential(nn.Linear(caution_dim, 16), nn.ReLU())

    def forward(self, observations: dict[str, torch.Tensor]) -> torch.Tensor:
        return torch.cat((self.bev_encoder(observations["bev"]),
                          self.scalar_encoder(observations["scalar"]),
                          self.caution_encoder(observations["caution"])), dim=1)


class DaggerAnchoredPPO(BCAnchoredPPO):
    """PPO with a frozen action anchor to the actual DAgger Model B policy."""

    def _bc_anchor_loss(self, observations: dict[str, torch.Tensor]) -> torch.Tensor:
        with torch.no_grad():
            target = self._bc_reference(
                observations["bev"], observations["scalar"], observations["caution"]
            )
        current = self.policy.get_distribution(observations).get_actions(deterministic=True)
        return F.mse_loss(current, target)


def _load_dagger(path: Path, device="cpu"):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if int(saved.get("in_channels", -1)) != 1 or int(saved.get("weather_dim", -1)) != 1:
        raise ValueError("Expected Model B DAgger checkpoint with one BEV channel and one caution input.")
    model = BEVScalarPolicy(1, 6, 1)
    model.load_state_dict(saved["model_state"], strict=True)
    model.to(device).eval()
    mean = np.asarray(saved["scalar_mean"], np.float32)
    std = np.maximum(np.asarray(saved["scalar_std"], np.float32), 1e-3)
    if mean.shape != (6,) or std.shape != (6,):
        raise ValueError("DAgger checkpoint must contain six scalar normalization values.")
    return model, mean, std, saved


def _copy_dagger_actor_to_ppo(ppo: DaggerAnchoredPPO, dagger: BEVScalarPolicy) -> None:
    fe = ppo.policy.features_extractor
    src = dagger.bev_encoder
    for dst_i, src_i in ((0, 0), (2, 2), (4, 4)):
        fe.bev_encoder[dst_i].load_state_dict(src[src_i].state_dict())
    # Repeat the DAgger global-average projection over the 8x8 map so the PPO
    # feature extractor initially computes the same channel-wise average.
    with torch.no_grad():
        fe.bev_encoder[7].weight.copy_(
            src[8].weight[:, :, None].expand(-1, -1, 64).reshape(128, -1) / 64.0
        )
        fe.bev_encoder[7].bias.copy_(src[8].bias)
    fe.scalar_encoder.load_state_dict(dagger.scalar_encoder.state_dict())
    fe.caution_encoder.load_state_dict(dagger.weather_encoder.state_dict())
    ppo.policy.mlp_extractor.policy_net[0].load_state_dict(dagger.action_head[0].state_dict())
    ppo.policy.action_net.load_state_dict(dagger.action_head[2].state_dict())
    with torch.no_grad():
        ppo.policy.log_std.fill_(-2.3)


def _build_model(env, dagger, *, seed: int, device: str,
                 learning_rate: float, n_steps: int, batch_size: int,
                 n_epochs: int, target_kl: float, anchor_coef: float, vf_coef: float = 0.5):
    model = DaggerAnchoredPPO(
        "MultiInputPolicy", env, learning_rate=learning_rate, n_steps=n_steps,
        batch_size=min(batch_size, n_steps), n_epochs=n_epochs, target_kl=target_kl,
        vf_coef=vf_coef,
        # SB3 requires gSDE when squash_output=True. This also keeps rollout
        # exploration smooth for continuous steering/throttle actions.
        use_sde=True, sde_sample_freq=4, seed=seed, device=device,
        policy_kwargs={
            "features_extractor_class": DaggerFusionFeatures,
            "net_arch": {"pi": [128], "vf": [128]},
            "activation_fn": nn.ReLU, "squash_output": True,
        }, verbose=1,
    )
    _copy_dagger_actor_to_ppo(model, dagger)
    dagger = dagger.to(model.device).eval()
    # Fail before training if the PPO actor is not functionally initialized to
    # reproduce the DAgger network (including its caution branch and tanh action).
    test_device = model.device
    rng = torch.Generator(device="cpu").manual_seed(7301)
    levels = torch.tensor([-1.0, 0.0, 0.5, 0.8, 0.9, 1.0])
    level_indices = torch.randint(0, len(levels), (4, 1, 64, 64), generator=rng)
    test_obs = {
        "bev": levels[level_indices].to(test_device),
        "scalar": torch.randn((4, 6), generator=rng).to(test_device),
        "caution": torch.rand((4, 1), generator=rng).to(test_device),
    }
    with torch.no_grad():
        dagger_actions = dagger(test_obs["bev"], test_obs["scalar"], test_obs["caution"])
        features = model.policy.features_extractor(test_obs)
        latent_pi, _ = model.policy.mlp_extractor(features)
        ppo_mean_actions = torch.tanh(model.policy.action_net(latent_pi))
        max_error = float(torch.max(torch.abs(dagger_actions - ppo_mean_actions)).cpu())
    if max_error > 1e-5:
        raise RuntimeError(f"PPO actor did not reproduce the DAgger initializer (max error {max_error:.3g}).")
    anchor = BEVScalarPolicy(1, 6, 1)
    anchor.load_state_dict(dagger.state_dict())
    model.set_bc_anchor(anchor, anchor_coef)
    return model


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def train(args) -> int:
    if args.estimator_type == "v4_threshold":
        estimator_sha256 = _sha256(args.sensor_weights)
        if estimator_sha256.lower() != V4_SENSOR_SHA256:
            raise ValueError(
                "Refusing v4 PPO training: estimator SHA-256 mismatch. "
                f"Expected {V4_SENSOR_SHA256}, got {estimator_sha256}."
            )
    dagger, mean, std, saved = _load_dagger(args.dagger_checkpoint)
    from yolo.yolo_utils import ensure_yolo_model
    torch.set_num_threads(args.torch_threads)
    yolo = ensure_yolo_model(args.device, args.yolo_model, None, args.confidence_threshold)
    yolo.inference_size = args.inference_size
    env = DaggerPPOEnv(
        yolo, mean, std, max_steps=args.max_steps, traffic_density=args.traffic_density,
        weather_conditions=PAPER_WEATHER,
        sensor_path=args.sensor_weights, start_seed=args.train_seed_start,
        num_scenarios=args.train_seed_count,
        stereo_scale=args.stereo_scale,
        estimator_type=args.estimator_type,
        training_seed_range=(args.train_seed_start, args.train_seed_start + args.train_seed_count),
        seed=args.seed,
    )
    monitored = Monitor(env, filename=str(args.output.parent / (args.output.stem + "_monitor.csv")))
    train_env = ScaledReward(monitored, args.reward_scale) if args.reward_scale != 1.0 else monitored
    model = _build_model(
        train_env, dagger, seed=args.seed, device=args.device,
        learning_rate=args.learning_rate, n_steps=args.n_steps,
        batch_size=args.batch_size, n_epochs=args.n_epochs,
        target_kl=args.target_kl, anchor_coef=args.anchor_coef, vf_coef=args.vf_coef,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    callback = CheckpointCallback(
        save_freq=args.checkpoint_every, save_path=str(args.output.parent / (args.output.stem + "_snapshots")),
        name_prefix=args.output.stem, save_replay_buffer=False, save_vecnormalize=False,
    ) if args.checkpoint_every > 0 else None
    try:
        model.learn(total_timesteps=args.timesteps, callback=callback, progress_bar=False)
        model.save(str(args.output))
    finally:
        env.close()
    zip_path = args.output if args.output.suffix == ".zip" else Path(str(args.output) + ".zip")
    metadata = {
        "algorithm": "PPO initialized from Model B DAgger and anchored to frozen DAgger actions",
        "dagger_checkpoint": str(args.dagger_checkpoint),
        "dagger_sha256": _sha256(args.dagger_checkpoint),
        "caution_sensor_weights": str(args.sensor_weights),
        "caution_sensor_weights_sha256": _sha256(args.sensor_weights),
        "scalar_mean": mean.tolist(), "scalar_std": std.tolist(),
        "scalar_mask": KEEP_SCALARS.tolist(),
        "timesteps": args.timesteps, "seed": args.seed,
        "traffic_density": args.traffic_density, "max_steps": args.max_steps,
        "train_scenario_seed_range": [args.train_seed_start, args.train_seed_start + args.train_seed_count - 1],
        "weather_conditions": [list(x) for x in PAPER_WEATHER],
        "inference_size": args.inference_size,
        "confidence_threshold": args.confidence_threshold,
        "stereo_scale": args.stereo_scale,
        "speckle_range": 2,
        "camera_mount": "reattach when MetaDrive ego origin changes",
        "bev": "CameraGridBuilder corrections + HD-map overlay; camera detections and stereo only for objects",
        "caution_estimator_type": args.estimator_type,
        "reward_scale": args.reward_scale, "vf_coef": args.vf_coef,
        "caution_input": ("v4 threshold estimator from weathered front-left image; no weather label to actor"
                          if args.estimator_type == "v4_threshold" else
                          "VisibilitySensor estimate from weathered front-left image; no weather label to actor"),
        "reward": "PDF MetaDrive reward with caution-estimated DAgger speed target and canonical mechanical energy penalty",
        "learning_rate": args.learning_rate, "n_steps": args.n_steps,
        "batch_size": args.batch_size, "n_epochs": args.n_epochs,
        "target_kl": args.target_kl, "dagger_anchor_coef": args.anchor_coef,
        "model_b_dagger_round": int(saved.get("round", -1)),
    }
    zip_path.with_suffix(".json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved DAgger-initialized PPO: {zip_path}")
    print(f"Saved metadata: {zip_path.with_suffix('.json')}")
    return 0


def _wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return None, None
    p = k / n; d = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return center - half, center + half


def _video_mosaic(env, condition, seed: int, step: int, action, speed_mps: float):
    """Build a camera/BEV view of the actual inputs used by the PPO policy."""
    import cv2

    tile_w, tile_h = 320, 240
    frames = env.current_state.frames
    camera_tiles = []
    camera_names = (
        ("front_left_camera", "FRONT LEFT"),
        ("front_right_camera", "FRONT RIGHT"),
        ("left_camera", "LEFT"),
        ("right_camera", "RIGHT"),
        ("rear_camera", "REAR"),
    )
    for key, label in camera_names:
        frame = np.asarray(frames[key])
        tile = cv2.resize(frame, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        cv2.putText(tile, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                    (255, 255, 255), 2, cv2.LINE_AA)
        camera_tiles.append(tile)

    bev_u8 = np.clip((env.current_state.bev_grid + 1.0) * 127.5, 0, 255).astype(np.uint8)
    bev_u8 = cv2.resize(bev_u8, (tile_w, tile_h), interpolation=cv2.INTER_NEAREST)
    bev_tile = cv2.cvtColor(bev_u8, cv2.COLOR_GRAY2BGR)
    cv2.putText(bev_tile, "POLICY BEV", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                (255, 255, 255), 2, cv2.LINE_AA)
    camera_tiles.append(bev_tile)

    header = np.zeros((70, tile_w * 3, 3), dtype=np.uint8)
    weather, level = condition
    cv2.putText(header, f"DAgger-initialized PPO | {weather} {level:.1f} | seed {seed}",
                (12, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (240, 240, 240), 2, cv2.LINE_AA)
    cv2.putText(
        header,
        f"step {step} | speed {speed_mps:.1f} m/s | caution {env.caution_value:.2f} "
        f"| steer {float(action[0]):+.2f} | longitudinal {float(action[1]):+.2f}",
        (12, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (220, 220, 220), 1, cv2.LINE_AA,
    )
    top = np.hstack(camera_tiles[:3])
    bottom = np.hstack(camera_tiles[3:])
    return np.vstack((header, top, bottom))


def _episode(env: DaggerPPOEnv, policy, model_name: str, seed: int,
             condition: tuple[str, float], dagger_mode: bool, *,
             video_path: Path | None = None, video_fps: int = 10):
    import time
    t0 = time.perf_counter()
    weather, level = condition
    env.weather, env.weather_level = weather, level
    obs, info = env.reset(seed=seed)
    speeds = [read_telemetry(env.simulator).speed_mps]
    depth_fracs = []
    caution_values = [float(env.caution_value)]
    policy_caution_values = []
    estimator = env.caution_sensor
    kind_trace = [int(estimator.kind_hat)] if hasattr(estimator, "kind_hat") else []
    fog_level_trace = [float(estimator.levels[1])] if hasattr(estimator, "levels") else []
    rain_level_trace = [float(estimator.levels[2])] if hasattr(estimator, "levels") else []
    boxes = {name: 0 for name in ("front_left_camera", "left_camera", "right_camera", "rear_camera")}
    hard_brake_steps = 0
    hard_brake_events = 0
    prev_hard = False
    last_info = dict(info)
    video_writer = None
    if video_path is not None:
        import cv2
        video_path.parent.mkdir(parents=True, exist_ok=True)
        video_writer = cv2.VideoWriter(
            str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), float(video_fps), (960, 550)
        )
        if not video_writer.isOpened():
            video_writer.release()
            raise RuntimeError(f"Could not open MP4 video writer for {video_path}")
    for name, detections in env.last_detections.items():
        boxes[name] = boxes.get(name, 0) + len(detections)
    if env.last_depth is not None:
        depth_fracs.append(float(np.mean(env.last_depth > 0)))
    try:
        if video_writer is not None:
            video_writer.write(_video_mosaic(env, condition, seed, 0, (0.0, 0.0), speeds[-1]))
        for step in range(1, env.max_steps + 1):
            if dagger_mode:
                tensors = [torch.from_numpy(obs[k][None]) for k in ("bev", "scalar", "caution")]
                with torch.no_grad():
                    action = policy(*tensors).squeeze(0).cpu().numpy()
            else:
                action, _ = policy.predict(obs, deterministic=True)
            obs, _, terminated, truncated, last_info = env.step(np.asarray(action, np.float32))
            caution_values.append(float(env.caution_value))
            policy_caution_values.append(float(env.policy_caution_value))
            if hasattr(estimator, "kind_hat"):
                kind_trace.append(int(estimator.kind_hat))
            if hasattr(estimator, "levels"):
                fog_level_trace.append(float(estimator.levels[1]))
                rain_level_trace.append(float(estimator.levels[2]))
            speed = read_telemetry(env.simulator).speed_mps
            acceleration = (speed - speeds[-1]) / env.energy_dt_s
            hard = acceleration < -2.0
            hard_brake_steps += int(hard)
            hard_brake_events += int(hard and not prev_hard)
            prev_hard = hard
            speeds.append(speed)
            for name, detections in env.last_detections.items():
                boxes[name] = boxes.get(name, 0) + len(detections)
            if env.last_depth is not None:
                depth_fracs.append(float(np.mean(env.last_depth > 0)))
            if video_writer is not None:
                video_writer.write(_video_mosaic(env, condition, seed, step, action, speed))
            if terminated or truncated:
                break
    finally:
        if video_writer is not None:
            video_writer.release()
    telemetry = read_telemetry(env.simulator)
    outcome = ("success" if last_info.get("arrive_dest") else
               "crash" if any(last_info.get(k) for k in ("crash_vehicle", "crash_object", "crash_building", "crash_human")) else
               "off_road" if last_info.get("out_of_road") else "timeout")
    energy = trace_energy(speeds, env.energy_dt_s, env.energy_params)
    class_names = ("clear", "fog", "rain")
    class_fractions = ({name: float(np.mean(np.asarray(kind_trace) == idx))
                        for idx, name in enumerate(class_names)} if kind_trace else {})
    class_counts = np.bincount(kind_trace, minlength=3) if kind_trace else np.zeros(3, dtype=int)
    class_mode = class_names[int(np.argmax(class_counts))] if kind_trace else None
    return {
        "model": model_name, "seed": seed, "weather": weather, "weather_level": level,
        "outcome": outcome, "collision": outcome == "crash", "off_road": outcome == "off_road",
        "route_completion": telemetry.route_completion, "steps": len(speeds) - 1,
        "duration_s": (len(speeds) - 1) * env.energy_dt_s,
        "mean_speed_mps": float(np.mean(speeds[1:])) if len(speeds) > 1 else 0.0,
        "max_speed_mps": float(np.max(speeds)) if speeds else 0.0,
        "hard_braking_steps": hard_brake_steps, "hard_braking_events": hard_brake_events,
        "estimated_energy_wh": energy["traction_pos_wh"],
        "distance_m": energy["distance_m"], "estimated_wh_per_km": energy["wh_per_km"],
        "min_front_stereo_valid_fraction": min(depth_fracs) if depth_fracs else None,
        "mean_front_stereo_valid_fraction": float(np.mean(depth_fracs)) if depth_fracs else None,
        "mean_caution": float(np.mean(caution_values)),
        "mean_policy_caution": float(np.mean(policy_caution_values)) if policy_caution_values else None,
        "est_class_mode": class_mode,
        "est_frac_clear": class_fractions.get("clear"),
        "est_frac_fog": class_fractions.get("fog"),
        "est_frac_rain": class_fractions.get("rain"),
        "est_mean_c": float(np.mean(caution_values)),
        "est_max_c": float(np.max(caution_values)),
        "est_mean_fog_sev": float(np.mean(fog_level_trace)) if fog_level_trace else None,
        "est_mean_rain_sev": float(np.mean(rain_level_trace)) if rain_level_trace else None,
        "yolo_front_left_boxes": boxes.get("front_left_camera", 0),
        "yolo_left_boxes": boxes.get("left_camera", 0),
        "yolo_right_boxes": boxes.get("right_camera", 0),
        "yolo_rear_boxes": boxes.get("rear_camera", 0),
        "energy_mass_kg": env.energy_params.mass_kg, "energy_dt_s": env.energy_dt_s,
        "video_file": str(video_path.resolve()) if video_path is not None else None,
        "wall_time_s": time.perf_counter() - t0,
    }


def _episode_raw_row(metrics, seed, weather, level, model_name, start_utc, end_utc, key):
    """Map PPO episode metrics to the shared episodes_raw.csv column schema."""
    outcome = metrics["outcome"]
    return {
        "model": model_name, "weather": f"{weather}:{level:.1f}", "severity": level,
        "seed": seed, "outcome": outcome, "success": outcome == "success",
        "collision": outcome == "crash", "off_road": outcome == "off_road",
        "timeout": outcome == "timeout", "route_completion": metrics["route_completion"],
        "steps": metrics["steps"], "duration_s": metrics["duration_s"],
        "mean_speed": metrics["mean_speed_mps"], "max_speed": metrics["max_speed_mps"],
        "hard_brake_steps": metrics["hard_braking_steps"],
        "hard_brake_events": metrics["hard_braking_events"],
        "energy_wh": metrics["estimated_energy_wh"], "distance_m": metrics["distance_m"],
        "wh_per_km": metrics["estimated_wh_per_km"],
        # This evaluator has no matching truth-object lead-gap hook; leave unavailable values blank.
        "min_gap_m": None, "mean_c_hat": metrics["mean_caution"],
        "est_class_mode": metrics.get("est_class_mode"),
        "est_frac_clear": metrics.get("est_frac_clear"),
        "est_frac_fog": metrics.get("est_frac_fog"),
        "est_frac_rain": metrics.get("est_frac_rain"),
        "est_mean_c": metrics.get("est_mean_c"),
        "est_max_c": metrics.get("est_max_c"),
        "est_mean_fog_sev": metrics.get("est_mean_fog_sev"),
        "est_mean_rain_sev": metrics.get("est_mean_rain_sev"),
        "start_utc": start_utc, "end_utc": end_utc,
        "runtime_s": metrics["wall_time_s"], "attempt": 1, "key": key,
    }


def _load_ppo_checkpoint(path: Path, device: str):
    """Reconstruct the known DAgger policy architecture independent of zip metadata.

    Older SB3/checkpoint combinations can restore a default 64-unit
    MultiInputPolicy (4103 input features) even though this checkpoint's saved
    weights require DaggerFusionFeatures (176 features) and 128-unit actor and
    critic heads. Explicitly supply the architecture used by _build_model.
    """
    policy_kwargs = {
        "features_extractor_class": DaggerFusionFeatures,
        "net_arch": {"pi": [128], "vf": [128]},
        "activation_fn": nn.ReLU,
        "squash_output": True,
    }
    model = DaggerAnchoredPPO.load(
        str(path), device=device,
        custom_objects={"policy_kwargs": policy_kwargs, "use_sde": True},
    )
    features_dim = int(model.policy.features_extractor.features_dim)
    actor_width = int(model.policy.mlp_extractor.latent_dim_pi)
    if features_dim != 176 or actor_width != 128:
        raise RuntimeError(
            "Loaded PPO architecture mismatch: expected DAgger features/head "
            f"176/128, got {features_dim}/{actor_width}."
        )
    return model


def evaluate(args) -> int:
    estimator_sha256 = _sha256(args.sensor_weights)
    if args.estimator_type == "v4_threshold" and estimator_sha256.lower() != V4_SENSOR_SHA256:
        raise RuntimeError(
            "Refusing to run v4 PPO evaluation: estimator SHA-256 mismatch. "
            f"Expected {V4_SENSOR_SHA256}, got {estimator_sha256}."
        )
    estimator_path = str(args.sensor_weights.resolve())
    dagger, mean, std, _ = _load_dagger(args.dagger_checkpoint)
    from yolo.yolo_utils import ensure_yolo_model
    torch.set_num_threads(args.torch_threads)
    yolo = ensure_yolo_model(args.device, args.yolo_model, None, args.confidence_threshold)
    yolo.inference_size = args.inference_size
    if args.policy == "ppo":
        if args.checkpoint is None:
            raise ValueError("--checkpoint is required when --policy ppo")
        policy = _load_ppo_checkpoint(args.checkpoint, args.device)
    else:
        policy = dagger
    conditions = PAPER_WEATHER if args.conditions == "paper" else tuple(
        (part.split(":")[0], float(part.split(":")[1])) for part in args.conditions.split(";")
    )
    seeds = range(args.seed_start, args.seed_start + args.episodes)
    model_name = (
        f"PPO_DAggerInit_{args.estimator_type}_caution_{args.caution_mode}"
        if args.policy == "ppo" else
        f"DAgger_ModelB_{args.estimator_type}_caution_{args.caution_mode}"
    )
    if args.caution_source == "oracle":
        model_name += "_oracle"
    elif args.caution_source == "noisy":
        model_name += f"_noisy{args.caution_noise_std:g}"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    episode_dir = args.output_dir / "episodes"
    episode_dir.mkdir(exist_ok=True)
    csv_path = args.output_dir / "episodes_raw.csv"
    rows = []
    completed = set()
    # JSON records are the resume source; CSV rows are also flushed after each episode.
    for json_path in sorted(episode_dir.glob("*.json")):
        saved = json.loads(json_path.read_text(encoding="utf-8"))
        rows.append(saved["metrics"])
        completed.add(saved["key"])
    if csv_path.exists():
        with csv_path.open("r", newline="", encoding="utf-8") as f:
            csv_keys = {r["key"] for r in csv.DictReader(f)}
        for json_path in sorted(episode_dir.glob("*.json")):
            saved = json.loads(json_path.read_text(encoding="utf-8"))
            if saved["key"] not in csv_keys:
                with csv_path.open("a", newline="", encoding="utf-8") as f:
                    csv.DictWriter(f, fieldnames=EPISODES_RAW_COLUMNS, extrasaction="ignore").writerow(saved["raw"])
    else:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=EPISODES_RAW_COLUMNS).writeheader()

    try:
        sensor_meta = json.loads(args.sensor_weights.read_text(encoding="utf-8"))
    except Exception:
        sensor_meta = {}
    try:
        git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT, text=True).strip()
    except Exception:
        git_commit = None
    manifest = {
        "model": model_name, "policy_type": args.policy,
        "checkpoint": str(args.checkpoint) if args.checkpoint else str(args.dagger_checkpoint),
        "checkpoint_sha256": _sha256(args.checkpoint) if args.checkpoint else _sha256(args.dagger_checkpoint),
        "dagger_checkpoint": str(args.dagger_checkpoint),
        "dagger_checkpoint_sha256": _sha256(args.dagger_checkpoint),
        "caution_estimator": estimator_path,
        "caution_estimator_sha256": estimator_sha256,
        "caution_estimator_hash_verified": args.estimator_type == "v4_threshold",
        "caution_estimator_type": args.estimator_type,
        "caution_dead_zone": sensor_meta.get("dead_zone"),
        "caution_mode": args.caution_mode, "caution_source": args.caution_source,
        "caution_noise_std": args.caution_noise_std, "code_commit": git_commit,
        "conditions": [list(c) for c in conditions],
        "seed_start": args.seed_start, "episodes_per_condition": args.episodes,
        "seed_set_status": "32000-32049 was previously inspected in earlier PPO evaluations; exploratory, not a blind holdout",
        "traffic_density": args.traffic_density, "max_steps": args.max_steps,
        "yolo_model": args.yolo_model, "inference_size": args.inference_size,
        "confidence_threshold": args.confidence_threshold, "stereo_scale": args.stereo_scale,
        "weather_rng": "same BEVDrivingEnv protocol used in PPO training; default_rng(scenario seed + 20261112)",
        "episode_csv_schema": "Model B episodes_raw.csv columns plus estimator_path and estimator_sha256; classifier-specific fields are recorded when available",
        "v4_caution_reference_means": {"fog:0.3": 0.31, "fog:0.6": 0.60, "fog:1.0": 0.99,
                                        "rain:0.3": 0.16, "rain:0.6": 0.59, "rain:1.0": 0.99},
        "video_dir": str(args.video_dir.resolve()) if args.video_dir is not None else None,
        "video_fps": args.video_fps if args.video_dir is not None else None,
        "min_gap_m": "unavailable in this evaluator; left blank",
    }
    (args.output_dir / "evaluation_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    try:
        for weather, level in conditions:
            env = DaggerPPOEnv(
                yolo, mean, std, weather=weather, weather_level=level,
                max_steps=args.max_steps, traffic_density=args.traffic_density,
                sensor_path=args.sensor_weights, start_seed=args.seed_start,
                num_scenarios=args.episodes, stereo_scale=args.stereo_scale,
                caution_input_enabled=(args.caution_mode == "on"),
                estimator_type=args.estimator_type,
                caution_source=args.caution_source, caution_noise_std=args.caution_noise_std,
            )
            try:
                for seed in seeds:
                    key = f"{model_name}__{weather}_{level}__s{seed}"
                    if key in completed:
                        continue
                    start_utc = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
                    video_path = (
                        args.video_dir / f"{weather}_{level:.2f}_seed_{seed}.mp4"
                        if args.video_dir is not None else None
                    )
                    metrics = _episode(
                        env, policy, model_name, seed, (weather, level), args.policy == "dagger",
                        video_path=video_path, video_fps=args.video_fps,
                    )
                    end_utc = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
                    raw = _episode_raw_row(metrics, seed, weather, level, model_name, start_utc, end_utc, key)
                    raw["estimator_path"] = estimator_path
                    raw["estimator_sha256"] = estimator_sha256
                    record = {**metrics, "key": key, "start_utc": start_utc, "end_utc": end_utc,
                              "estimator_path": estimator_path, "estimator_sha256": estimator_sha256}
                    tmp_json = episode_dir / f"{key}.json.tmp"
                    json_path = episode_dir / f"{key}.json"
                    tmp_json.write_text(json.dumps({"key": key, "metrics": record, "raw": raw}, indent=2), encoding="utf-8")
                    tmp_json.replace(json_path)
                    with csv_path.open("a", newline="", encoding="utf-8") as f:
                        csv.DictWriter(f, fieldnames=EPISODES_RAW_COLUMNS, extrasaction="ignore").writerow(raw)
                        f.flush()
                    rows.append(record)
                    completed.add(key)
                    print(json.dumps({"episode_metrics": record, "episodes_raw": raw}, ensure_ascii=False), flush=True)
                    print(f"Completed and flushed {weather}:{level:g} seed={seed} ({len(completed)} episode rows on disk)", flush=True)
            finally:
                env.close()
    finally:
        policy = None
    summary = []
    model_names = (model_name,)
    v4_caution_reference = {"fog:0.3": 0.31, "fog:0.6": 0.60, "fog:1.0": 0.99,
                            "rain:0.3": 0.16, "rain:0.6": 0.59, "rain:1.0": 0.99}
    for model_name in model_names:
        for weather, level in conditions:
            cell = [r for r in rows if r["model"] == model_name and r["weather"] == weather and r["weather_level"] == level]
            n = len(cell); success = sum(r["outcome"] == "success" for r in cell)
            lo, hi = _wilson(success, n)
            summary.append({
                "model": model_name, "weather": weather, "intensity": level,
                "episodes": n, "successes": success, "success_rate": success / n if n else None,
                "wilson95_low": lo, "wilson95_high": hi,
                "crashes": sum(r["outcome"] == "crash" for r in cell),
                "off_road": sum(r["outcome"] == "off_road" for r in cell),
                "timeouts": sum(r["outcome"] == "timeout" for r in cell),
                "mean_route_completion": float(np.mean([r["route_completion"] for r in cell])) if cell else None,
                "mean_speed_mps": float(np.mean([r["mean_speed_mps"] for r in cell])) if cell else None,
                "mean_hard_braking_events": float(np.mean([r["hard_braking_events"] for r in cell])) if cell else None,
                "mean_estimated_wh_per_km": float(np.nanmean([r["estimated_wh_per_km"] for r in cell])) if cell else None,
                "successful_wh_per_km_n": sum(r["outcome"] == "success" and np.isfinite(r["estimated_wh_per_km"]) for r in cell),
                "successful_mean_estimated_wh_per_km": (float(np.nanmean([r["estimated_wh_per_km"] for r in cell if r["outcome"] == "success"])) if any(r["outcome"] == "success" for r in cell) else None),
                "mean_front_depth_valid_fraction": float(np.mean([r["mean_front_stereo_valid_fraction"] for r in cell if r["mean_front_stereo_valid_fraction"] is not None])) if cell else None,
                "mean_caution": float(np.mean([r["mean_caution"] for r in cell])) if cell else None,
                "v4_reference_mean_caution": (v4_caution_reference.get(f"{weather}:{level:.1f}")
                                               if args.estimator_type == "v4_threshold" else None),
            })
    summary_path = args.output_dir / "condition_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]) if summary else ["model"])
        writer.writeheader(); writer.writerows(summary)
    for row in summary:
        print("Condition aggregate: " + json.dumps(row), flush=True)
        if row["v4_reference_mean_caution"] is not None:
            print("V4 caution reference check: " + json.dumps({
                "weather": f'{row["weather"]}:{row["intensity"]:.1f}',
                "reference_mean_caution": row["v4_reference_mean_caution"],
                "measured_mean_caution": row["mean_caution"],
            }), flush=True)
    print(f"Saved per-episode results: {csv_path}")
    print(f"Saved condition summary: {summary_path}")
    return 0


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    tr = sub.add_parser("train")
    tr.add_argument("--dagger-checkpoint", type=Path, default=DEFAULT_DAGGER)
    tr.add_argument("--sensor-weights", type=Path, default=DEFAULT_SENSOR)
    tr.add_argument("--estimator-type", choices=("visibility_sensor", "v4_threshold"),
                    default="visibility_sensor",
                    help="caution estimator used by the actor input during PPO training")
    tr.add_argument("--output", type=Path, default=Path("bev_policy/checkpoints/ppo_from_modelB_dagger_v1"))
    tr.add_argument("--timesteps", type=int, default=20000)
    tr.add_argument("--max-steps", type=int, default=600)
    tr.add_argument("--seed", type=int, default=20261201)
    tr.add_argument("--traffic-density", type=float, default=0.05)
    tr.add_argument("--train-seed-start", type=int, default=10000)
    tr.add_argument("--train-seed-count", type=int, default=20000)
    tr.add_argument("--learning-rate", type=float, default=1e-5)
    tr.add_argument("--n-steps", type=int, default=512)
    tr.add_argument("--batch-size", type=int, default=64)
    tr.add_argument("--n-epochs", type=int, default=2)
    tr.add_argument("--target-kl", type=float, default=0.005)
    tr.add_argument("--anchor-coef", type=float, default=5.0)
    tr.add_argument("--checkpoint-every", type=int, default=5000)
    tr.add_argument("--reward-scale", type=float, default=1.0)
    tr.add_argument("--vf-coef", type=float, default=0.5)
    tr.add_argument("--yolo-model", default="weights/yolov8n.pt")
    tr.add_argument("--inference-size", type=int, default=640)
    tr.add_argument("--stereo-scale", type=float, default=1.0)
    tr.add_argument("--confidence-threshold", type=float, default=0.4)
    tr.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    tr.add_argument("--torch-threads", type=int, default=2)
    ev = sub.add_parser("evaluate")
    ev.add_argument("--dagger-checkpoint", type=Path, default=DEFAULT_DAGGER)
    ev.add_argument("--sensor-weights", type=Path, default=DEFAULT_SENSOR)
    ev.add_argument("--estimator-type", choices=("visibility_sensor", "v4_threshold"),
                    default="visibility_sensor",
                    help="visibility_sensor (checkpoint training-time) or v4 classifier with P(fog/rain)>0.5")
    ev.add_argument("--policy", choices=("dagger", "ppo"), default="ppo",
                    help="Evaluate the standalone DAgger policy or its PPO refinement.")
    ev.add_argument("--checkpoint", type=Path, default=None,
                    help="PPO checkpoint; required only when --policy ppo.")
    ev.add_argument("--output-dir", type=Path, default=Path("bev_policy/outputs/ppo_from_modelB_dagger_50seed"))
    ev.add_argument("--seed-start", type=int, default=32000)
    ev.add_argument("--episodes", type=int, default=50)
    ev.add_argument("--max-steps", type=int, default=1600)
    ev.add_argument("--traffic-density", type=float, default=0.05)
    ev.add_argument("--conditions", default="paper", help="paper or semicolon list e.g. clear:0;fog:0.3")
    ev.add_argument("--ppo-only", action="store_true",
                    help="accepted for compatibility; this evaluator always runs PPO only")
    ev.add_argument("--caution-mode", choices=("on", "off"), default="on",
                    help="feed the trained caution estimate to PPO, or force the actor input to zero")
    ev.add_argument("--caution-source", choices=("estimated", "oracle", "noisy"), default="estimated",
                    help="estimated = image estimator (default, unchanged); oracle = true severity; "
                         "noisy = estimate + Gaussian noise, clipped to [0,1]")
    ev.add_argument("--caution-noise-std", type=float, default=0.0)
    ev.add_argument("--yolo-model", default="weights/yolov8n.pt")
    ev.add_argument("--inference-size", type=int, default=640)
    ev.add_argument("--stereo-scale", type=float, default=1.0)
    ev.add_argument("--confidence-threshold", type=float, default=0.4)
    ev.add_argument("--video-dir", type=Path, default=None,
                    help="Optional directory for per-episode camera/BEV MP4 videos.")
    ev.add_argument("--video-fps", type=int, default=10)
    ev.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    ev.add_argument("--torch-threads", type=int, default=2)
    return parser


def main() -> int:
    args = _parser().parse_args()
    required_paths = [args.dagger_checkpoint, args.sensor_weights]
    if args.command == "evaluate" and args.policy == "ppo" and args.checkpoint is not None:
        required_paths.append(args.checkpoint)
    for path in required_paths:
        if not path.is_file():
            raise FileNotFoundError(path)
    if args.command == "train":
        if args.timesteps < 1 or args.train_seed_count < 1 or args.n_steps < 2:
            raise ValueError("Training timesteps, scenario count, and n_steps must be positive.")
        if args.train_seed_start < 10000 or args.train_seed_start + args.train_seed_count > 30000:
            raise ValueError("PPO training scenario IDs must stay in the reserved training range 10000-29999.")
        return train(args)
    if args.seed_start < 10 or args.episodes < 1 or args.max_steps < 1 or args.video_fps < 1:
        raise ValueError("Evaluation seed/episode/step settings are invalid.")
    eval_end = args.seed_start + args.episodes
    if args.seed_start < 30000 and eval_end > 10000:
        raise ValueError("Evaluation seeds overlap the reserved PPO training scenario range 10000-29999.")
    return evaluate(args)


if __name__ == "__main__":
    raise SystemExit(main())

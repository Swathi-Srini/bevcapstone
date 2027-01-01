"""Fail unless the initial PPO actor reproduces the given no-caution checkpoint's actions."""
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

from bev_policy import dagger_ppo_nocaution as nc


class SpaceEnv(gym.Env):
    observation_space = gym.spaces.Dict({
        "bev": gym.spaces.Box(-1.0, 1.0, shape=(1, 64, 64), dtype=np.float32),
        "scalar": gym.spaces.Box(-np.inf, np.inf, shape=(6,), dtype=np.float32),
    })
    action_space = gym.spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)


policy = nc.load_bc(Path(sys.argv[1]))[0]
model = nc.build_model(SpaceEnv(), policy, n_steps=64)
rng = torch.Generator().manual_seed(11)
batch = {"bev": torch.rand((64, 1, 64, 64), generator=rng), "scalar": torch.randn((64, 6), generator=rng)}
with torch.no_grad():
    error = (nc.actor_actions(model, batch) - policy(batch["bev"], batch["scalar"])).abs().max().item()
print(f"initial PPO actor vs checkpoint, max action difference: {error:.2e}")
sys.exit(0 if error < 1e-5 else 1)

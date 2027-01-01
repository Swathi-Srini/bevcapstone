"""PPO-noCaution: no caution input, no caution from the env, actor initialised to BC. No simulator."""
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch

from bev_policy import dagger_ppo, dagger_ppo_nocaution as nc, ppo
from bev_policy.model import BEVScalarPolicy
from bev_state.assembler import StateObservation

OBS_SPACE = gym.spaces.Dict({
    "bev": gym.spaces.Box(-1.0, 1.0, shape=(1, 64, 64), dtype=np.float32),
    "scalar": gym.spaces.Box(-np.inf, np.inf, shape=(6,), dtype=np.float32),
})


class SpaceEnv(gym.Env):
    observation_space = OBS_SPACE
    action_space = gym.spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        return OBS_SPACE.sample(), {}

    def step(self, action):
        return OBS_SPACE.sample(), 0.0, True, False, {}


def fixed_batch():
    rng = torch.Generator().manual_seed(11)
    levels = torch.tensor([-1.0, 0.0, 0.5, 0.8, 0.9, 1.0])
    return {"bev": levels[torch.randint(0, 6, (8, 1, 64, 64), generator=rng)],
            "scalar": torch.randn((8, 6), generator=rng)}


def test_no_caution_input():
    torch.manual_seed(0)
    bc = BEVScalarPolicy(1, 6, 0, bev_pool_size=1)
    assert bc.weather_encoder is None
    model = nc.build_model(SpaceEnv(), bc, n_steps=64)
    assert set(model.observation_space.spaces) == {"bev", "scalar"}
    assert model.policy.features_extractor.features_dim == 160
    assert not any("caution" in n or "weather" in n for n, _ in model.policy.named_parameters())


DAGGER = Path("bev_rl/adaptive/results/camera_dagger_nocaution/e2e_nocaut/iter_3.pt")


@pytest.mark.parametrize("source", ["random", "trained", "dagger"])
def test_initial_actor_reproduces_bc(source):
    torch.manual_seed(1)
    if source == "trained":
        if not nc.DEFAULT_BC.is_file():
            pytest.skip("camera-BEV BC checkpoint not present")
        bc = nc.load_bc(nc.DEFAULT_BC)[0]
    elif source == "dagger":
        if not DAGGER.is_file():
            pytest.skip("no-caution DAgger checkpoint not present")
        bc = nc.load_bc(DAGGER)[0]
    else:
        bc = BEVScalarPolicy(1, 6, 0, bev_pool_size=1).eval()
    model = nc.build_model(SpaceEnv(), bc, n_steps=64)
    batch = fixed_batch()
    with torch.no_grad():
        expected = bc(batch["bev"], batch["scalar"])
        assert torch.allclose(nc.actor_actions(model, batch), expected, atol=1e-5)
        assert float(model._bc_anchor_loss(batch)) < 1e-9
    assert model._bc_loss_coef == 10.0
    assert not any(p.requires_grad for p in model._bc_reference.parameters())


class FakeSimulator:
    def close(self):
        pass


def test_env_passes_no_caution(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("caution estimator must not be constructed")

    monkeypatch.setattr(dagger_ppo, "VisibilitySensor", forbidden)
    monkeypatch.setattr(dagger_ppo, "ThresholdEstimator", forbidden)
    monkeypatch.setattr(ppo, "make_env", lambda **kwargs: FakeSimulator())
    monkeypatch.setattr(nc, "frame_from_sensor", lambda sim, name: np.zeros((2, 2, 3), np.uint8))
    monkeypatch.setattr(nc, "run_perception", lambda frames, *a, **k: (frames, {}, None, None))
    mean, std = np.arange(6, dtype=np.float32), np.ones(6, dtype=np.float32)
    env = nc.NoCautionEnv(None, mean, std, weather="fog", weather_level=1.0)
    state = StateObservation(np.zeros((64, 64), np.float32), np.full(6, 5.0, np.float32), (), {}, None)
    monkeypatch.setattr(env.assembler, "assemble", lambda **kwargs: state)
    monkeypatch.setattr(env.builder, "build", lambda objects, sim: state.bev_grid)
    env.caution_value = 1.0  # reward-only value must not reach the observation
    obs = env._observation({})
    assert set(env.observation_space.spaces) == set(obs) == {"bev", "scalar"}
    assert env.caution_sensor is None
    np.testing.assert_allclose(obs["scalar"], [5.0, 4.0, 0.0, 0.0, 0.0, 0.0])


def test_reward_uses_true_level_only_for_target_speed(monkeypatch):
    monkeypatch.setattr(ppo, "make_env", lambda **kwargs: FakeSimulator())
    env = nc.NoCautionEnv(None, np.zeros(6), np.ones(6))

    def fake_reset(self, *, seed=None, options=None):
        return {}, {}

    monkeypatch.setattr(ppo.BEVDrivingEnv, "reset", fake_reset)
    monkeypatch.setattr(nc, "set_dry_friction", lambda sim: None)
    for weather, level, expected in (("clear", 0.0, 0.0), ("fog", 0.6, 0.6), ("rain", 1.0, 1.0)):
        env.episode_weather, env.episode_level = weather, level
        env.reset(seed=1)
        assert env.caution_value == expected

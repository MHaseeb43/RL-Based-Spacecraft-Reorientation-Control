"""
Tests for the training callbacks (WP 4200). They use FakeSim from test_env.py instead of Basilisk.
"""

import csv

import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import DummyVecEnv

from rl_reorientation.training import RewardTermsCallback
from test_env import make_env

SHORT_PHASE = {"name": "test", "timesteps": 0, "initial_angle_deg": [5.0, 20.0], "initial_rate_deg_s": [0.0, 0.0],
               "max_steps": 20, "uncertainty_scale": 0.0}


class FakeLogger:
    """Collects every value given to record_mean, one list per key"""

    def __init__(self):
        self.values = {}

    def record_mean(self, key, value, exclude=None):
        self.values.setdefault(key, []).append(value)


class FakeModel:
    """The two things a callback needs from a model: the logger and the environment"""

    def __init__(self, env):
        self.logger = FakeLogger()
        self.env = env
        self.num_timesteps = 0

    def get_env(self):
        return self.env


def test_reward_terms_add_up_to_episode_reward():
    """The logged terms of every episode must add up exactly to the reward the agent received"""
    env, _ = make_env(phase=SHORT_PHASE)
    model = FakeModel(env)
    callback = RewardTermsCallback()
    callback.init_callback(model)

    env.action_space.seed(0)
    env.reset(seed=0)
    episode_returns = []
    episode_return = 0.0
    while len(episode_returns) < 3:
        _, reward, terminated, truncated, info = env.step(env.action_space.sample())
        episode_return += reward
        done = terminated or truncated
        callback.update_locals({"infos": [info], "dones": [done]})
        callback.on_step()
        if done:
            episode_returns.append(episode_return)
            episode_return = 0.0
            env.reset()

    logged = model.logger.values
    term_keys = [k for k in logged if k.startswith("reward_terms/")]
    assert {"reward_terms/progress", "reward_terms/goal", "reward_terms/effort"} <= set(term_keys)
    for ep in range(3):
        logged_total = sum(logged[k][ep] for k in term_keys)
        assert np.isclose(logged_total, episode_returns[ep])
    assert len(logged["episode/success"]) == 3
    assert set(logged["episode/success"]) <= {0.0, 1.0}
    assert set(logged["episode/terminated"]) <= {0.0, 1.0}
    assert all(0 <= g <= SHORT_PHASE["max_steps"] for g in logged["episode/goal_steps"])
    assert all(a >= 0.0 for a in logged["episode/final_angle_deg"])


def test_reward_terms_reach_sac_log(tmp_path):
    """Short SAC run (no gradient steps): the reward terms must show up in the training log"""
    env, _ = make_env(phase=SHORT_PHASE)
    model = SAC("MlpPolicy", DummyVecEnv([lambda: env]), learning_starts=10_000, seed=0, device="cpu")
    model.set_logger(configure(str(tmp_path), ["csv"]))
    model.learn(total_timesteps=200, callback=RewardTermsCallback())

    with open(tmp_path / "progress.csv") as f:
        rows = list(csv.DictReader(f))
    assert rows, "nothing was logged"
    assert "reward_terms/progress" in rows[0]
    assert "episode/success" in rows[0]
    assert np.isfinite(float(rows[-1]["reward_terms/progress"]))

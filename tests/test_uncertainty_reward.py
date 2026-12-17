"""
Tests for the uncertainty sampling (inertia, disturbance torque) and the reward function.
"""

import numpy as np
import pytest

from rl_reorientation.config import load_project_config
from rl_reorientation.envs.reward import compute_reward
from rl_reorientation.sim import Perturbation, sample_perturbation
from rl_reorientation.sim.uncertainty import is_valid_inertia


@pytest.fixture
def config():
    """All project configs (spacecraft, env, uncertainty)"""
    return load_project_config()


@pytest.mark.parametrize("scale, max_rel", [(1 / 3, 0.10), (2 / 3, 0.20), (1.0, 0.30)])
def test_inertia_within_range_and_valid(config, scale, max_rel):
    """Sampled inertias stay inside +-10/20/30 %, use that range, and are physically valid"""
    rng = np.random.default_rng(0)
    J0 = np.diag(config["spacecraft"]["hub"]["inertia"])
    rel = []
    for _ in range(300):
        J = sample_perturbation(config["spacecraft"], config["uncertainty"], scale, rng).inertia
        assert is_valid_inertia(J)
        rel.append(np.diag(J) / J0 - 1.0)
    rel = np.abs(rel)
    assert rel.max() <= max_rel + 1e-9
    assert rel.max() > 0.9 * max_rel                       # the range is really used


def test_invalid_inertia_detected():
    """Inertias that are not physically possible are found"""
    assert not is_valid_inertia(np.diag([1.0, 1.0, 3.0]))  # breaks the triangle inequality
    assert not is_valid_inertia(np.diag([1.0, -1.0, 1.0]))
    assert is_valid_inertia(np.diag([1.0, 1.0, 1.5]))


def test_nominal_has_no_disturbance(config):
    """The nominal model has no disturbance torque"""
    p = Perturbation.nominal(config["spacecraft"])
    for t in (0.0, 12.3, 100.0):
        np.testing.assert_allclose(p.external_torque(t), 0.0)


def test_periodic_disturbance(config):
    """The period is inside the configured range, and over one period only the constant part is left"""
    p = sample_perturbation(config["spacecraft"], config["uncertainty"], 1.0, np.random.default_rng(1))
    lo, hi = config["uncertainty"]["external_torque"]["period_range_s"]
    assert lo <= p.ext_torque_period <= hi

    times = np.linspace(0.0, p.ext_torque_period, 200, endpoint=False)
    tau = []
    for t in times:
        tau.append(p.external_torque(t))
    tau = np.array(tau)
    np.testing.assert_allclose(tau.mean(axis=0), p.ext_torque_const_B, atol=1e-12)   # periodic part averages out
    assert np.ptp(tau, axis=0).max() > 0.0


def test_reward_goal_requires_rest(config):
    """The goal bonus only comes when the satellite is on the target AND at rest"""
    cfg = config["env"]["reward"]
    zeros = np.zeros(3)
    _, at_rest, _ = compute_reward(0.1, 0.1, zeros, np.zeros(3), cfg)
    _, moving, _ = compute_reward(0.1, 0.1, zeros, np.array([0.05, 0, 0]), cfg)
    assert at_rest["goal"] == cfg["goal_bonus"]
    assert moving["goal"] == -cfg["time_penalty"]


def test_rates_in_deg_s(config):
    """Goal and rate penalty use the rate in deg/s"""
    cfg = dict(config["env"]["reward"])
    cfg["w_rate"] = 0.1
    zeros = np.zeros(3)
    goal = cfg["goal_rate_deg_s"]

    _, slow, _ = compute_reward(0.1, 0.1, zeros, np.deg2rad([0.9 * goal, 0, 0]), cfg)
    _, fast, _ = compute_reward(0.1, 0.1, zeros, np.deg2rad([1.1 * goal, 0, 0]), cfg)
    assert slow["goal"] == cfg["goal_bonus"]
    assert fast["goal"] == -cfg["time_penalty"]

    _, terms, _ = compute_reward(10.0, 10.0, zeros, np.deg2rad([3.0, 0, 4.0]), cfg)
    assert terms["rate"] == pytest.approx(-0.5)


def test_progress_telescopes(config):
    """Slewing back and forth earns no progress reward in total"""
    cfg = config["env"]["reward"]
    angles = [90.0, 60.0, 80.0, 40.0, 70.0, 90.0]
    total = 0.0
    for prev_angle, angle in zip(angles[:-1], angles[1:]):
        _, terms, _ = compute_reward(angle, prev_angle, np.zeros(3), np.zeros(3), cfg)
        total += terms["progress"]
    assert total == pytest.approx(0.0)


def test_termination(config):
    """Too fast -> episode ends with the penalty; without term_cfg it never ends early"""
    cfg = config["env"]["reward"]
    term = dict(config["env"]["termination"])
    term["max_rate_deg_s"] = 6.0                             # compute_reward gets the number the env resolved
    fast = np.deg2rad([6.0 * 1.01, 0.0, 0.0])

    _, terms, terminated = compute_reward(10.0, 10.0, np.zeros(3), fast, cfg, term)
    assert terminated
    assert terms["termination"] == -term["penalty"]

    _, _, terminated = compute_reward(10.0, 10.0, np.zeros(3), fast, cfg, None)
    assert not terminated

"""
Environment tests with a simple numpy rigid-body model standing in for Basilisk.
They check the env interface, the observation layout and the body-torque sign convention.
"""

import copy
import itertools

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from rl_reorientation import attitude as att
from rl_reorientation.config import load_project_config, load_yaml
from rl_reorientation.envs import ReorientationEnv
from rl_reorientation.envs.reorientation_env import max_body_rate
from rl_reorientation.evaluation.monte_carlo import monte_carlo
from rl_reorientation.sim import BasiliskReorientationSim, SimState
from rl_reorientation.sim.allocation import allocate_body_torque, rw_axes_matrix


class FakeSim(BasiliskReorientationSim):
    """
    Rigid body + reaction wheels, explicit Euler with substeps (no gyroscopic terms).
    Follows the step() interface contract of BasiliskReorientationSim: body torque commands are split
    with the nominal wheel axes (as rwMotorTorque), the true (possibly misaligned) axes act on the hub.
    Wheel speed limit as in Basilisk: a motor torque that would push |Omega_i| beyond omega_max is set to 0.
    """

    def reset(self, sigma_BN, omega_BN_B, sigma_RN, perturbation, wheel_speeds=None):
        self.p = perturbation
        self.J = perturbation.inertia
        self.Gs = perturbation.spin_axes_B.T                                   # true axes
        self.Gs_nominal = rw_axes_matrix(self.sc_cfg["reaction_wheels"]["spin_axes_B"])
        self.Js = float(self.sc_cfg["reaction_wheels"]["Js"])
        self.t, self.sigma, self.omega, self.sigma_RN = 0.0, np.array(sigma_BN), np.array(omega_BN_B), sigma_RN
        self.Omega = np.zeros(self.n_wheels) if wheel_speeds is None else np.array(wheel_speeds)
        return self._state(np.zeros(self.n_wheels))

    def step(self, cmd):
        u_cmd = allocate_body_torque(cmd, self.Gs_nominal) if self.control == "body_torque" else cmd
        u = np.clip(u_cmd, -self.u_max, self.u_max)                            # RW effector torque limit
        n_sub = int(round(self.dt / self.integration_dt))
        u_sum = np.zeros(self.n_wheels)
        for _ in range(n_sub):
            u_app = np.where(np.abs(self.Omega + self.integration_dt * u / self.Js) > self.omega_max, 0.0, u)
            s = self.sigma
            B = (1 - s @ s) * np.eye(3) + 2 * att.tilde(s) + 2 * np.outer(s, s)
            self.sigma = att.mrp_shadow(s + self.integration_dt * 0.25 * B @ self.omega)
            tau = -self.Gs @ u_app + self.p.external_torque(self.t)
            self.omega = self.omega + self.integration_dt * np.linalg.solve(self.J, tau)
            self.Omega = self.Omega + self.integration_dt * u_app / self.Js
            u_sum += u_app
            self.t += self.integration_dt
        self.t = round(self.t, 9)
        return self._state(u_sum / n_sub)                                      # mean applied torque

    def _state(self, u):
        sigma_BR = att.mrp_error(self.sigma, self.sigma_RN)
        # Inertial reference -> omega_RN = 0, so omega_BR_B = omega_BN_B
        return SimState(self.t, self.sigma.copy(), self.omega.copy(), sigma_BR, self.omega.copy(),
                        self.Omega.copy(), np.array(u, dtype=float))


def make_env(phase=None, config=None):
    config = config or load_project_config()
    sim_cfg = config["env"]["simulation"]
    return ReorientationEnv(config, phase=phase, sim=FakeSim(config["spacecraft"], sim_cfg["dt"], sim_cfg["integration_dt"])), config



def frame_dim(env):
    return 4 + 3 + env.n_wheels + env.action_dim


def test_gymnasium_api():
    env, _ = make_env({"max_steps": 20})
    check_env(env, skip_render_check=True)


def test_default_action_is_body_torque():
    env, _ = make_env()
    assert env.action_type == "body_torque" and env.sim.control == "body_torque"
    assert env.action_space.shape == (3,)
    assert env.observation_space.shape == (14,)          # 4 + 3 + 4 wheels + 3 previous action



def test_quaternion_observation():
    env, _ = make_env({"max_steps": 5})
    for seed in range(20):
        obs, info = env.reset(seed=seed)
        q = obs[:4]
        assert obs.shape == (frame_dim(env),)
        assert q[0] >= 0.0                                   # short rotation, no q / -q ambiguity
        assert np.isclose(np.linalg.norm(q), 1.0, atol=1e-6)
        assert np.rad2deg(2 * np.arccos(q[0])) == pytest.approx(info["angle_deg"], abs=1e-3)


def test_rest_to_rest_default():
    env, _ = make_env()
    _, info = env.reset(seed=3)
    assert np.allclose(info["omega_BR_B"], 0.0)


def test_frame_stacking():
    env, config = make_env({"max_steps": 10})
    config["env"]["observation"]["stack_frames"] = 3
    sim_cfg = config["env"]["simulation"]
    env = ReorientationEnv(config, sim=FakeSim(config["spacecraft"], sim_cfg["dt"], sim_cfg["integration_dt"]))
    frame = frame_dim(env)
    obs, _ = env.reset(seed=0)
    assert obs.shape == (3 * frame,)
    np.testing.assert_allclose(obs[:frame], obs[-frame:])    # filled with the first frame
    obs, *_ = env.step(np.ones(env.action_dim))
    assert not np.allclose(obs[-frame:], obs[:frame])        # newest frame last
    check_env(env, skip_render_check=True)


def test_body_torque_allocation():
    """Allocation (reference for rwMotorTorque): the hub receives exactly the commanded body torque."""
    env, _ = make_env()
    env.reset(seed=0)
    Gs = env.sim.Gs_nominal
    L = np.array([0.5, -0.2, 0.1]) * env.action_scale
    u = allocate_body_torque(L, Gs)
    np.testing.assert_allclose(-Gs @ u, L, atol=1e-15)
    assert np.isclose(np.linalg.norm(u), np.linalg.norm(np.linalg.lstsq(-Gs, L, rcond=None)[0]))  # minimum norm

    _, _, _, _, info = env.step(np.array([1.0, 0.0, 0.0]))
    np.testing.assert_allclose(info["wheel_torques"], allocate_body_torque([env.action_scale, 0, 0], Gs))


def test_body_torque_box_within_wheel_limit():
    """Computed L_max: every action in [-1, 1]^3 maps to wheel torques within u_max, the worst corner reaches it."""
    env, config = make_env()
    Gs = rw_axes_matrix(config["spacecraft"]["reaction_wheels"]["spin_axes_B"])
    for a in np.random.default_rng(0).uniform(-1.0, 1.0, (1000, 3)):
        assert np.max(np.abs(allocate_body_torque(a * env.action_scale, Gs))) <= env.sim.u_max * (1 + 1e-12)
    corners = [allocate_body_torque(np.array(c) * env.action_scale, Gs) for c in itertools.product((-1.0, 1.0), repeat=3)]
    assert np.max(np.abs(corners)) == pytest.approx(env.sim.u_max)

    config["env"]["action"]["body_torque_max"] = 1e-4                  # explicit numeric override
    env, _ = make_env(config=config)
    assert env.action_scale == 1e-4


def test_body_torque_sign():
    """Interface contract: a positive x body torque command increases omega_x (check for the Basilisk sim too)."""
    env, _ = make_env({"initial_angle_deg": [90.0, 90.0]})
    env.reset(seed=0)
    _, _, _, _, info = env.step(np.array([1.0, 0.0, 0.0]))
    assert info["omega_BR_B"][0] > 0.0


def test_wheel_torque_option():
    config = load_project_config()
    config["env"]["action"]["type"] = "wheel_torque"
    env, _ = make_env({"max_steps": 20}, config)
    assert env.sim.control == "wheel_torque"
    assert env.action_space.shape == (env.n_wheels,)
    assert env.observation_space.shape == (4 + 3 + 2 * env.n_wheels,)
    check_env(env, skip_render_check=True)


def test_termination_on_spin_up():
    """With the auto max_rate (below the reachable rate), full torque about z must trigger termination."""
    env, config = make_env({"initial_angle_deg": [90.0, 90.0], "max_steps": 100000})
    assert env.max_rate < env.max_achievable_rate
    env.reset(seed=0)
    terminated, steps = False, 0
    action = np.array([0.0, 0.0, 1.0])                    # full torque about z spins the spacecraft up
    while not terminated and steps < 5000:
        _, reward, terminated, truncated, info = env.step(action)
        steps += 1
    assert terminated and not truncated
    assert info["reward_terms"]["termination"] == -config["env"]["termination"]["penalty"]


def test_max_rate_auto():
    env, config = make_env()
    assert config["env"]["termination"]["max_rate"] == "auto"     # resolved on the env, config not mutated
    achievable = max_body_rate(config["spacecraft"])
    assert 0.0 < env.max_rate < achievable                        # strictly below, otherwise it never triggers
    assert env.term_cfg["max_rate"] == env.max_rate

    config["env"]["termination"]["max_rate"] = 0.05               # explicit numeric override
    env, _ = make_env(config=config)
    assert env.max_rate == 0.05


def test_max_rate_auto_reachable_with_more_inertia():
    """auto max_rate (from the nominal config) stays below the max achievable rate with +30 % inertia."""
    env, config = make_env()
    heavy = copy.deepcopy(config["spacecraft"])
    heavy["hub"]["inertia"] = (1.3 * np.array(heavy["hub"]["inertia"])).tolist()
    assert env.max_rate < max_body_rate(heavy)


def test_rate_scale_auto():
    env, config = make_env()
    assert config["env"]["observation"]["rate_scale"] == "auto"   # resolved on the env, config not mutated
    assert env.rate_scale == pytest.approx(max_body_rate(config["spacecraft"]) / 2.0)

    config["env"]["observation"]["rate_scale"] = 0.1              # explicit numeric override
    env, _ = make_env(config=config)
    assert env.rate_scale == 0.1


def test_rate_observation_within_clip():
    """Full torque about z until the wheels saturate: the rate observation never reaches the +-2 clip."""
    config = load_project_config()
    config["env"]["termination"]["max_rate"] = 1e9                # no termination, cover the whole reachable range
    env, _ = make_env({"initial_angle_deg": [90.0, 90.0], "max_steps": 100000}, config)
    env.reset(seed=0)
    peak = 0.0
    for _ in range(1000):                                         # 100 s, all wheels saturate on the way
        obs, *_ = env.step(np.array([0.0, 0.0, 1.0]))
        peak = max(peak, np.max(np.abs(obs[4:7])))                # omega_BR_B / rate_scale
    assert peak < 2.0
    assert peak > 1.9                                             # the range is actually used


def test_wheel_speed_limit_and_saturation_penalty():
    """Constant full torque: wheels stop at omega_max (as in Basilisk) and the saturation penalty triggers."""
    env, _ = make_env({"initial_angle_deg": [90.0, 90.0], "max_steps": 100000})
    env.reset(seed=0)
    action = np.array([1.0, 0.0, 0.0])
    penalized, max_speed = False, 0.0
    for _ in range(1000):
        _, _, terminated, _, info = env.step(action)
        assert not terminated
        max_speed = max(max_speed, np.max(np.abs(info["wheel_speeds"])))
        penalized = penalized or info["reward_terms"]["wheel_saturation"] < 0.0
    assert penalized
    assert max_speed <= env.sim.omega_max


def test_planning_horizon_covers_braking():
    """Horizon dt/(1-gamma) must exceed the time to brake from 0.1 rad/s about the axis with the largest inertia."""
    env, config = make_env()
    J_max = np.max(np.diag(config["spacecraft"]["hub"]["inertia"]))
    t_brake = 0.1 * J_max / env.action_scale
    for algo in ("sac", "ppo"):
        gamma = load_yaml(f"algorithms/{algo}.yaml")["hyperparameters"]["gamma"]
        assert config["env"]["simulation"]["dt"] / (1.0 - gamma) > t_brake


def test_monte_carlo_with_uncertainty():
    env, config = make_env({"initial_angle_deg": [10.0, 90.0], "max_steps": 200, "uncertainty_scale": 1.0})
    zero_torque = lambda obs, info: np.zeros(3)  # stand-in controller (PD baseline: WP 3400, teammate)
    df = monte_carlo(env, zero_torque, n_episodes=3, settling_cfg=config["env"]["settling"])
    assert len(df) == 3
    expected = {"initial_error_deg", "final_error_deg", "steady_state_error_deg", "settling_time_s",
                "control_effort_l1", "control_effort_l2", "max_torque", "seed", "return"}
    assert expected <= set(df.columns)

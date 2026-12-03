"""
Tests for the environment. A simple numpy satellite model (FakeSim) stands in for Basilisk.
They check the environment interface, the state layout, the "auto" settings and the body torque sign.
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
    Satellite with reaction wheels in plain numpy (explicit Euler with small substeps, no gyroscopic terms).
    It follows the step() contract of BasiliskReorientationSim:
    - a body torque command is split across the wheels with the NOMINAL wheel axes (like rwMotorTorque),
      the true (maybe misaligned) axes act on the satellite
    - wheel speed limit like in Basilisk: a motor torque that would push |Omega_i| over omega_max is set to 0
    """

    def reset(self, sigma_BN, omega_BN_B, sigma_RN, perturbation, wheel_speeds=None):
        """
        :param sigma_BN:  start attitude (MRP)
        :param omega_BN_B:  start angular velocity [rad/s]
        :param sigma_RN:  target attitude (MRP)
        :param perturbation:  Perturbation of this episode (true inertia, wheel axes, disturbances)
        :param wheel_speeds:  start wheel speeds [rad/s], all zero if None
        :return: SimState
        """
        # -------------------------
        # 1 - Satellite and wheels
        # -------------------------
        self.p = perturbation
        self.J = perturbation.inertia                      # true inertia of this episode
        self.Gs = perturbation.spin_axes_B.T               # true wheel axes (one column per wheel)
        self.Gs_nominal = rw_axes_matrix(self.sc_cfg["reaction_wheels"]["spin_axes_B"])  # axes from the config
        self.Js = float(self.sc_cfg["reaction_wheels"]["Js"])

        # -------------------------
        # 2 - Start state
        # -------------------------
        self.t = 0.0
        self.sigma = np.array(sigma_BN)
        self.omega = np.array(omega_BN_B)
        self.sigma_RN = sigma_RN
        if wheel_speeds is None:
            self.Omega = np.zeros(self.n_wheels)
        else:
            self.Omega = np.array(wheel_speeds)
        return self._state(np.zeros(self.n_wheels))

    def step(self, cmd):
        """
        Move the simulation forward by dt.

        :param cmd:  body torque [Nm] (3 values) or one torque per wheel [Nm] in wheel_torque mode
        :return: SimState
        """
        if self.control == "body_torque":
            u_cmd = allocate_body_torque(cmd, self.Gs_nominal)  # split the body torque across the wheels
        else:
            u_cmd = cmd
        u = np.clip(u_cmd, -self.u_max, self.u_max)              # motor torque limit of each wheel

        n_sub = int(round(self.dt / self.integration_dt))         # small physics steps per control step
        u_sum = np.zeros(self.n_wheels)
        for _ in range(n_sub):
            # wheel speed limit: no torque if it would push the wheel over omega_max
            next_speed = self.Omega + self.integration_dt * u / self.Js
            u_applied = np.where(np.abs(next_speed) > self.omega_max, 0.0, u)

            # attitude (MRP kinematics)
            s = self.sigma
            B = (1 - s @ s) * np.eye(3) + 2 * att.tilde(s) + 2 * np.outer(s, s)
            self.sigma = att.mrp_shadow(s + self.integration_dt * 0.25 * B @ self.omega)

            # the wheels push the satellite with -Gs u, plus the disturbance torque
            tau = -self.Gs @ u_applied + self.p.external_torque(self.t)
            self.omega = self.omega + self.integration_dt * np.linalg.solve(self.J, tau)
            self.Omega = self.Omega + self.integration_dt * u_applied / self.Js

            u_sum += u_applied
            self.t += self.integration_dt
        self.t = round(self.t, 9)
        return self._state(u_sum / n_sub)                         # mean applied torque over the step

    def _state(self, u):
        """Pack the current values into a SimState"""
        sigma_BR = att.mrp_error(self.sigma, self.sigma_RN)
        # the target doesn't rotate (omega_RN = 0), so omega_BR_B = omega_BN_B
        return SimState(self.t, self.sigma.copy(), self.omega.copy(), sigma_BR, self.omega.copy(),
                        self.Omega.copy(), np.array(u, dtype=float))


def make_env(phase=None, config=None):
    """Environment with FakeSim instead of Basilisk. Returns (env, config)"""
    if config is None:
        config = load_project_config()
    sim_cfg = config["env"]["simulation"]
    sim = FakeSim(config["spacecraft"], sim_cfg["dt"], sim_cfg["integration_dt"])
    env = ReorientationEnv(config, phase=phase, sim=sim)
    return env, config


def frame_dim(env):
    """Size of one observation frame: quaternion + rate + wheel speeds + previous action"""
    return 4 + 3 + env.n_wheels + env.action_dim


def full_torque_about(config, fastest):
    """
    Full body torque action about the main axis where the wheels can reach the highest (or lowest) rate.
    Rate per axis k: Js * Omega_max * sum_i |g_i . e_k| / J_kk (same as max_body_rate, but for every axis)

    :param config:  project config
    :param fastest:  True -> axis with the highest reachable rate, False -> lowest
    :return: action with 1.0 on that axis
    """
    rw = config["spacecraft"]["reaction_wheels"]
    Gs = rw_axes_matrix(rw["spin_axes_B"])
    omega_max = float(rw["omega_max_rpm"]) * 2.0 * np.pi / 60.0
    reach = float(rw["Js"]) * omega_max * np.sum(np.abs(Gs), axis=1) / np.diag(config["spacecraft"]["hub"]["inertia"])
    if fastest:
        k = int(np.argmax(reach))
    else:
        k = int(np.argmin(reach))
    action = np.zeros(3)
    action[k] = 1.0
    return action


def test_gymnasium_api():
    """The environment follows the Gymnasium rules"""
    env, _ = make_env({"max_steps": 20})
    check_env(env, skip_render_check=True)


def test_default_action_is_body_torque():
    """By default the agent outputs a 3-axis body torque, and the state has 13 values"""
    env, _ = make_env()
    assert env.action_type == "body_torque"
    assert env.sim.control == "body_torque"
    assert env.action_space.shape == (3,)
    assert env.observation_space.shape == (13,)          # 4 + 3 + 3 wheels + 3 previous action


def test_quaternion_observation():
    """The quaternion in the state has length 1, q0 >= 0, and gives the error angle"""
    env, _ = make_env({"max_steps": 5})
    for seed in range(20):
        obs, info = env.reset(seed=seed)
        q = obs[:4]
        assert obs.shape == (frame_dim(env),)
        assert q[0] >= 0.0                                   # short rotation, no q / -q ambiguity
        assert np.isclose(np.linalg.norm(q), 1.0, atol=1e-6)
        assert np.rad2deg(2 * np.arccos(q[0])) == pytest.approx(info["angle_deg"], abs=1e-3)


def test_rest_to_rest_default():
    """Episodes start at rest"""
    env, _ = make_env()
    _, info = env.reset(seed=3)
    assert np.allclose(info["omega_BR_B"], 0.0)


def test_frame_stacking():
    """With stack_frames = 3 the state holds the last 3 frames, oldest first"""
    env, config = make_env({"max_steps": 10})
    config["env"]["observation"]["stack_frames"] = 3
    sim_cfg = config["env"]["simulation"]
    env = ReorientationEnv(config, sim=FakeSim(config["spacecraft"], sim_cfg["dt"], sim_cfg["integration_dt"]))
    frame = frame_dim(env)

    obs, _ = env.reset(seed=0)
    assert obs.shape == (3 * frame,)
    np.testing.assert_allclose(obs[:frame], obs[-frame:])    # at the start: copies of the first frame

    obs, _, _, _, _ = env.step(np.ones(env.action_dim))
    assert not np.allclose(obs[-frame:], obs[:frame])        # newest frame is last
    check_env(env, skip_render_check=True)


def test_body_torque_allocation():
    """Allocation (reference for rwMotorTorque): the satellite gets exactly the commanded body torque"""
    env, _ = make_env()
    env.reset(seed=0)
    Gs = env.sim.Gs_nominal
    L = np.array([0.5, -0.2, 0.1]) * env.action_scale
    u = allocate_body_torque(L, Gs)
    np.testing.assert_allclose(-Gs @ u, L, atol=1e-15)
    smallest = np.linalg.lstsq(-Gs, L, rcond=None)[0]
    assert np.isclose(np.linalg.norm(u), np.linalg.norm(smallest))  # smallest wheel torques

    _, _, _, _, info = env.step(np.array([1.0, 0.0, 0.0]))
    np.testing.assert_allclose(info["wheel_torques"], allocate_body_torque([env.action_scale, 0, 0], Gs))


def test_body_torque_box_within_wheel_limit():
    """Computed L_max: no action in [-1, 1]^3 needs more than u_max on a wheel, the worst corner needs exactly u_max"""
    env, config = make_env()
    Gs = rw_axes_matrix(config["spacecraft"]["reaction_wheels"]["spin_axes_B"])

    actions = np.random.default_rng(0).uniform(-1.0, 1.0, (1000, 3))
    for a in actions:
        u = allocate_body_torque(a * env.action_scale, Gs)
        assert np.max(np.abs(u)) <= env.sim.u_max * (1 + 1e-12)

    worst = 0.0
    for corner in itertools.product((-1.0, 1.0), repeat=3):
        u = allocate_body_torque(np.array(corner) * env.action_scale, Gs)
        worst = max(worst, np.max(np.abs(u)))
    assert worst == pytest.approx(env.sim.u_max)

    # a number in the config overrides the computed value
    config["env"]["action"]["body_torque_max"] = 1e-4
    env, _ = make_env(config=config)
    assert env.action_scale == 1e-4


def test_body_torque_sign():
    """Interface contract: a positive x body torque makes omega_x bigger (check this for the Basilisk sim too)"""
    env, _ = make_env({"initial_angle_deg": [90.0, 90.0]})
    env.reset(seed=0)
    _, _, _, _, info = env.step(np.array([1.0, 0.0, 0.0]))
    assert info["omega_BR_B"][0] > 0.0


def test_wheel_torque_option():
    """Option wheel_torque: one action per wheel"""
    config = load_project_config()
    config["env"]["action"]["type"] = "wheel_torque"
    env, _ = make_env({"max_steps": 20}, config)
    assert env.sim.control == "wheel_torque"
    assert env.action_space.shape == (env.n_wheels,)
    assert env.observation_space.shape == (4 + 3 + 2 * env.n_wheels,)
    check_env(env, skip_render_check=True)


def test_termination_on_spin_up():
    """With the auto max_rate (below the reachable rate), full torque about the fastest axis must end the episode"""
    env, config = make_env({"initial_angle_deg": [90.0, 90.0], "max_steps": 100000})
    assert env.max_rate < env.max_achievable_rate
    env.reset(seed=0)

    action = full_torque_about(config, fastest=True)      # spins the satellite up about its fastest axis
    terminated = False
    steps = 0
    while not terminated and steps < 5000:
        _, reward, terminated, truncated, info = env.step(action)
        steps += 1
    assert terminated and not truncated
    assert info["reward_terms"]["termination"] == -config["env"]["termination"]["penalty"]


def test_max_rate_auto():
    """auto max_rate is below the fastest reachable rate, and a number overrides it"""
    env, config = make_env()
    assert config["env"]["termination"]["max_rate"] == "auto"     # the config itself is not changed
    achievable = max_body_rate(config["spacecraft"])
    assert 0.0 < env.max_rate < achievable                        # strictly below, otherwise it never triggers
    assert env.term_cfg["max_rate"] == env.max_rate

    config["env"]["termination"]["max_rate"] = 0.05
    env, _ = make_env(config=config)
    assert env.max_rate == 0.05


def test_max_rate_auto_reachable_with_more_inertia():
    """auto max_rate (from the nominal config) is still reachable with +30 % inertia"""
    env, config = make_env()
    heavy = copy.deepcopy(config["spacecraft"])
    heavy["hub"]["inertia"] = (1.3 * np.array(heavy["hub"]["inertia"])).tolist()
    assert env.max_rate < max_body_rate(heavy)


def test_rate_scale_auto():
    """auto rate_scale is half the fastest reachable rate, and a number overrides it"""
    env, config = make_env()
    assert config["env"]["observation"]["rate_scale"] == "auto"   # the config itself is not changed
    assert env.rate_scale == pytest.approx(max_body_rate(config["spacecraft"]) / 2.0)

    config["env"]["observation"]["rate_scale"] = 0.1
    env, _ = make_env(config=config)
    assert env.rate_scale == 0.1


def test_rate_observation_within_clip():
    """Full torque about the fastest axis until the wheels saturate: the rate in the state never reaches the +-2 clip"""
    config = load_project_config()
    config["env"]["termination"]["max_rate"] = 1e9                # no termination, cover the whole reachable range
    env, _ = make_env({"initial_angle_deg": [90.0, 90.0], "max_steps": 100000}, config)
    env.reset(seed=0)

    action = full_torque_about(config, fastest=True)
    peak = 0.0
    for _ in range(1000):                                         # the wheels saturate on the way
        obs, _, _, _, _ = env.step(action)
        peak = max(peak, np.max(np.abs(obs[4:7])))                # omega_BR_B / rate_scale
    assert peak < 2.0
    assert peak > 1.9                                             # the range is really used


def test_wheel_speed_limit_and_saturation_penalty():
    """Constant full torque: the wheels stop at omega_max (like in Basilisk) and the saturation penalty triggers.
    Uses the slowest axis, where the satellite can't spin fast enough to trigger termination"""
    env, config = make_env({"initial_angle_deg": [90.0, 90.0], "max_steps": 100000})
    env.reset(seed=0)

    action = full_torque_about(config, fastest=False)
    penalized = False
    max_speed = 0.0
    for _ in range(1000):
        _, _, terminated, _, info = env.step(action)
        assert not terminated
        max_speed = max(max_speed, np.max(np.abs(info["wheel_speeds"])))
        if info["reward_terms"]["wheel_saturation"] < 0.0:
            penalized = True
    assert penalized
    assert max_speed <= env.sim.omega_max


def test_planning_horizon_covers_braking():
    """The horizon dt/(1-gamma) is longer than braking from 0.1 rad/s about the axis with the biggest inertia"""
    env, config = make_env()
    J_max = np.max(np.diag(config["spacecraft"]["hub"]["inertia"]))
    t_brake = 0.1 * J_max / env.action_scale
    for algo in ("sac", "ppo"):
        gamma = load_yaml(f"algorithms/{algo}.yaml")["hyperparameters"]["gamma"]
        horizon = config["env"]["simulation"]["dt"] / (1.0 - gamma)
        assert horizon > t_brake


def test_monte_carlo_with_uncertainty():
    """The Monte Carlo runner gives one row of metrics per episode"""
    env, config = make_env({"initial_angle_deg": [10.0, 90.0], "max_steps": 200, "uncertainty_scale": 1.0})

    def zero_torque(obs, info):
        """Stand-in controller (PD baseline: WP 3400, teammate)"""
        return np.zeros(3)

    df = monte_carlo(env, zero_torque, n_episodes=3, settling_cfg=config["env"]["settling"])
    assert len(df) == 3
    expected = {"initial_error_deg", "final_error_deg", "steady_state_error_deg", "settling_time_s",
                "control_effort_l1", "control_effort_l2", "max_torque", "seed", "return"}
    assert expected <= set(df.columns)

"""
Gymnasium environment wrapper around the Basilisk simulation (WP 3200).

State space  (WP 2100): [q_BR (4), omega_BR_B / rate_scale (3), Omega / Omega_max (N), a_prev (N)]
                        q_BR is the error quaternion (scalar first) with q0 >= 0, i.e. the short rotation.
                        Basilisk works with MRPs; sigma_BR is converted here (same as RigidBodyKinematics.MRP2EP).
                        Optionally the last `stack_frames` observations are stacked.
Action space (WP 2200): normalized body control torque a in [-1, 1]^3, L = a * L_max   (action.type: body_torque,
                        default, supervisor decision). The simulator splits L across the wheels with Basilisk's
                        rwMotorTorque module.
                        Option: normalized RW motor torques a in [-1, 1]^N, u = a * u_max (action.type: wheel_torque)
Reward       (WP 2300): see rl_reorientation/envs/reward.py
"""

import itertools
from collections import deque

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from rl_reorientation.attitude import (mrp_add, mrp_shadow, mrp_to_quat, principal_angle, random_mrp,
                                       random_mrp_with_angle, random_unit_vector)
from rl_reorientation.envs.reward import compute_reward
from rl_reorientation.sim import BasiliskReorientationSim, Perturbation, sample_perturbation
from rl_reorientation.sim.allocation import allocate_body_torque, rw_axes_matrix

# Phase used when no curriculum phase is given (large-angle rest-to-rest)
DEFAULT_PHASE = {
    "name": "default",
    "initial_angle_deg": [0.0, 180.0],
    "initial_rate_deg_s": [0.0, 0.0],
    "max_steps": 3000,
    "uncertainty_scale": 0.0,
}

OBS_BOUND = 2.0
ATTITUDE_DIMS = {"quaternion": 4, "mrp": 3}
MAX_RATE_FACTOR = 0.7     # termination.max_rate: auto -> 0.7 x max achievable body rate (below it even at +30 % J)
RATE_SCALE_FACTOR = 0.5   # observation.rate_scale: auto -> max achievable body rate / 2 (reachable range inside +-2)


def max_body_rate(sc_cfg):
    """
    Largest body rate [rad/s] the wheels can produce about a principal axis, starting from rest.
    For each axis e_k: h_k = Js * Omega_max * sum_i |g_i . e_k|,  rate_k = h_k / J_kk.
    """
    rw = sc_cfg["reaction_wheels"]
    Gs = rw_axes_matrix(rw["spin_axes_B"])
    omega_max = float(rw["omega_max_rpm"]) * 2.0 * np.pi / 60.0
    h = float(rw["Js"]) * omega_max * np.sum(np.abs(Gs), axis=1)
    return float(np.max(h / np.diag(np.asarray(sc_cfg["hub"]["inertia"], dtype=float))))


def max_body_torque(u_max, Gs):
    """
    Largest L_max for which every action in [-1, 1]^3 is reachable without clipping a wheel:
    L_max = u_max / max over the 8 corners c in {-1, 1}^3 of ||allocate_body_torque(c, Gs)||_inf.
    The allocation is linear, so the worst case of the action box lies at a corner.
    """
    worst = max(np.max(np.abs(allocate_body_torque(np.array(c), Gs)))
                for c in itertools.product((-1.0, 1.0), repeat=3))
    return float(u_max / worst)


class ReorientationEnv(gym.Env):
    """Spacecraft reorientation with reaction wheels."""

    metadata = {"render_modes": []}

    def __init__(self, config, phase=None, sim=None):
        """
        Args:
            config: dict from rl_reorientation.config.load_project_config()
            phase: curriculum phase dict (see configs/curriculum/*.yaml), defaults to DEFAULT_PHASE
            sim: optional simulator instance with the BasiliskReorientationSim interface
        """
        super().__init__()
        self.sc_cfg = config["spacecraft"]
        self.env_cfg = config["env"]
        self.unc_cfg = config["uncertainty"]
        sim_cfg = self.env_cfg["simulation"]
        self.action_type = self.env_cfg["action"]["type"]
        self.sim = sim or BasiliskReorientationSim(self.sc_cfg, sim_cfg["dt"], sim_cfg["integration_dt"],
                                                   control=self.action_type)
        self.sim.control = self.action_type   # simulator interprets step(cmd) accordingly
        self.n_wheels = self.sim.n_wheels
        self.set_phase(phase or DEFAULT_PHASE)

        obs_cfg = self.env_cfg["observation"]
        if obs_cfg["attitude"] not in ATTITUDE_DIMS:
            raise ValueError(f"observation.attitude must be one of {list(ATTITUDE_DIMS)}")
        # Physical command = normalized action * action_scale
        if self.action_type == "body_torque":
            self.action_dim = 3
            body_torque_max = self.env_cfg["action"].get("body_torque_max")
            if body_torque_max is None:   # L_max from the NOMINAL axes, so the whole action box is reachable
                Gs = rw_axes_matrix(self.sc_cfg["reaction_wheels"]["spin_axes_B"])
                self.action_scale = max_body_torque(self.sim.u_max, Gs)
            else:
                self.action_scale = float(body_torque_max)
        elif self.action_type == "wheel_torque":
            self.action_dim = self.n_wheels
            self.action_scale = self.sim.u_max
        else:
            raise ValueError("action.type must be 'body_torque' or 'wheel_torque'")

        # "auto" values are resolved from the max achievable body rate and stored on the env (config untouched)
        self.max_achievable_rate = max_body_rate(self.sc_cfg)
        rate_scale = obs_cfg["rate_scale"]
        self.rate_scale = RATE_SCALE_FACTOR * self.max_achievable_rate if rate_scale == "auto" else float(rate_scale)

        # Termination limit: "auto" -> MAX_RATE_FACTOR x max achievable body rate
        term_cfg = self.env_cfg.get("termination")
        self.max_rate = None
        self.term_cfg = None
        if term_cfg is not None:
            max_rate = term_cfg["max_rate"]
            self.max_rate = MAX_RATE_FACTOR * self.max_achievable_rate if max_rate == "auto" else float(max_rate)
            self.term_cfg = {**term_cfg, "max_rate": self.max_rate}

        self.stack_frames = int(obs_cfg.get("stack_frames", 1))
        frame_dim = ATTITUDE_DIMS[obs_cfg["attitude"]] + 3 * obs_cfg["include_rate"] \
            + self.n_wheels * obs_cfg["include_wheel_speeds"] + self.action_dim * obs_cfg["include_prev_action"]
        # All entries are normalized to ~[-1, 1] and clipped to the bounds
        self.observation_space = spaces.Box(-OBS_BOUND, OBS_BOUND, shape=(frame_dim * self.stack_frames,),
                                            dtype=np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(self.action_dim,), dtype=np.float32)

        self.state = None
        self.perturbation = None
        self.prev_action = np.zeros(self.action_dim)
        self.prev_angle_deg = 0.0
        self.steps = 0
        self._frames = deque(maxlen=self.stack_frames)

    def set_phase(self, phase):
        """Switch the curriculum phase (call via VecEnv.env_method('set_phase', phase))."""
        self.phase = {**DEFAULT_PHASE, **phase}
        self.max_steps = int(self.phase["max_steps"])

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random

        # Random target attitude and initial attitude error within the phase range
        sigma_RN = random_mrp(rng)
        angle = np.deg2rad(rng.uniform(*self.phase["initial_angle_deg"]))
        sigma_BN = mrp_add(random_mrp_with_angle(angle, rng), sigma_RN)
        rate = np.deg2rad(rng.uniform(*self.phase["initial_rate_deg_s"]))
        omega_BN_B = rate * random_unit_vector(rng)

        scale = float(self.phase["uncertainty_scale"])
        self.perturbation = sample_perturbation(self.sc_cfg, self.unc_cfg, scale, rng) if scale > 0.0 \
            else Perturbation.nominal(self.sc_cfg)

        self.state = self.sim.reset(sigma_BN, omega_BN_B, sigma_RN, self.perturbation)
        self.prev_action = np.zeros(self.action_dim)
        self.prev_angle_deg = np.rad2deg(principal_angle(self.state.sigma_BR))
        self.steps = 0

        frame = self._frame()
        self._frames.clear()
        for _ in range(self.stack_frames):
            self._frames.append(frame)
        return self._observe(), self._info()

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        self.state = self.sim.step(action * self.action_scale)
        self.steps += 1

        angle_deg = np.rad2deg(principal_angle(self.state.sigma_BR))
        reward, terms, terminated = compute_reward(
            angle_deg, self.prev_angle_deg, action, self.state.omega_BR_B, self.state.wheel_speeds,
            self.sim.omega_max, self.env_cfg["reward"], self.term_cfg)
        self.prev_angle_deg = angle_deg
        self.prev_action = action

        truncated = (not terminated) and self.steps >= self.max_steps
        self._frames.append(self._frame())
        info = self._info()
        info["reward_terms"] = terms
        return self._observe(), reward, terminated, truncated, info

    def _frame(self):
        """One normalized (and optionally noisy) observation frame."""
        obs_cfg = self.env_cfg["observation"]
        p = self.perturbation
        sigma = self.state.sigma_BR
        omega = self.state.omega_BR_B
        if p.attitude_noise_std > 0.0:
            sigma = mrp_add(self.np_random.normal(0.0, p.attitude_noise_std / 4.0, 3), sigma)
        if p.rate_noise_std > 0.0:
            omega = omega + self.np_random.normal(0.0, p.rate_noise_std, 3)

        # Short-rotation MRP -> quaternion with q0 >= 0 (removes the q / -q ambiguity)
        parts = [mrp_to_quat(mrp_shadow(sigma)) if obs_cfg["attitude"] == "quaternion" else mrp_shadow(sigma)]
        if obs_cfg["include_rate"]:
            parts.append(omega / self.rate_scale)
        if obs_cfg["include_wheel_speeds"]:
            parts.append(self.state.wheel_speeds / self.sim.omega_max)
        if obs_cfg["include_prev_action"]:
            parts.append(self.prev_action)
        return np.clip(np.concatenate(parts), -OBS_BOUND, OBS_BOUND)

    def _observe(self):
        """Stacked observation, oldest frame first."""
        return np.concatenate(self._frames).astype(np.float32)

    def _info(self):
        """Physical state for evaluation, logging and classical baselines (PD baseline: WP 3400, teammate)."""
        s = self.state
        return {
            "time": s.time,
            "sigma_BR": s.sigma_BR.copy(),
            "q_BR": mrp_to_quat(mrp_shadow(s.sigma_BR)),
            "omega_BR_B": s.omega_BR_B.copy(),
            "wheel_speeds": s.wheel_speeds.copy(),
            "wheel_torques": s.wheel_torques.copy(),
            "angle_deg": float(np.rad2deg(principal_angle(s.sigma_BR))),
        }

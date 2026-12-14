"""
Gymnasium environment wrapper around the Basilisk simulation (WP 3200).

State space  (WP 2100): [q_BR (4), omega_BR_B / rate_scale (3), Omega / Omega_max (N), a_prev (N)]
                        q_BR is the error quaternion (scalar first) with q0 >= 0, i.e. the short rotation.
                        Basilisk works with MRPs; sigma_BR is converted here (same as RigidBodyKinematics.MRP2EP).
                        Optionally the last stack_frames observations are stacked.
Action space (WP 2200): Action space (WP 2200):
                        Normalized body torque commands a in [-1, 1]^3.
                        BasiliskReorientationSim scales these by 0.001 Nm and handles reaction-wheel torque allocation.
Reward       (WP 2300): see rl_reorientation/envs/reward.py
"""

from collections import deque

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from rl_reorientation.attitude import (mrp_shadow, mrp_to_quat, principal_angle,
                                       random_mrp_with_angle)
from rl_reorientation.envs.reward import compute_reward
from rl_reorientation.sim.basilisk_sim import \
    BasiliskReorientationSim

# Phase used when no curriculum phase is given (large-angle rest-to-rest)
DEFAULT_PHASE = {
    "name": "default",
    "initial_angle_deg": [0.0, 180.0],
    "max_steps": 3000,
    "uncertainty_scale": 0.0,
}

OBS_BOUND = 2.0
SEED = 42

# Keep in sync with basilisk_sim.py
N_WHEELS = 3
OMEGA_MAX = 6000.0 * 2.0 * np.pi / 60.0  # [rad/s] wheel speed limit (6000 RPM)
MAX_MOI_UNCERTAINTY = 0.3  # inertia uncertainty fraction at uncertainty_scale = 1


class ReorientationEnv(gym.Env):
    """Spacecraft reorientation with reaction wheels."""

    metadata = {"render_modes": []}

    def __init__(self, config, phase=None):
        """
        Args:
            config: dict from rl_reorientation.config.load_project_config()
            phase: curriculum phase dict (see configs/curriculum/*.yaml), defaults to DEFAULT_PHASE
        """
        super().__init__()
        self.sc_cfg = config["spacecraft"]
        self.env_cfg = config["env"]
        self.unc_cfg = config["uncertainty"]
        sim_cfg = self.env_cfg["simulation"]
        self.sim = BasiliskReorientationSim(SEED, sim_cfg["dt"], sim_cfg["integration_dt"])
        self.n_wheels = N_WHEELS
        self.set_phase(phase or DEFAULT_PHASE)

        obs_cfg = self.env_cfg["observation"]

        self.action_dim = 3

        self.stack_frames = int(obs_cfg.get("stack_frames", 1))

        frame_dim = (
                4
                + 3 * obs_cfg["include_rate"]
                + self.n_wheels * obs_cfg["include_wheel_speeds"]
                + self.action_dim * obs_cfg["include_prev_action"]
        )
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
        if seed is not None:
            self.sim.rng = np.random.default_rng(seed)
        rng = self.np_random

        # Random target attitude and fixed initial attitude
        sigma_RN = np.zeros(3)
        angle = np.deg2rad(rng.uniform(*self.phase["initial_angle_deg"]))
        sigma_BN = random_mrp_with_angle(angle, rng)

        scale = float(self.phase["uncertainty_scale"])
        self.perturbation = self._sample_perturbation(scale, rng)  # SIM: was sample_perturbation / Perturbation.nominal

        self.state = self.sim.reset(sigma_BN, sigma_RN, self.perturbation)
        self.prev_action = np.zeros(self.action_dim)
        self.prev_angle_deg = np.rad2deg(principal_angle(self.state.sigma_BR))
        self.steps = 0

        frame = self._frame()
        self._frames.clear()
        for _ in range(self.stack_frames):
            self._frames.append(frame)
        return self._observe(), self._info()

    @staticmethod
    def _sample_perturbation(scale, rng):
        """SIM: perturbation vector in the format of BasiliskReorientationSim.reset():
        [inertia_uncertainty (fraction), constant_torque (0..1), periodic_torque (0..1)]"""
        if scale <= 0.0:
            return np.zeros(3)
        return scale * np.array([MAX_MOI_UNCERTAINTY, rng.uniform(0.0, 1.0), rng.uniform(0.0, 1.0)])

    def step(self, action):
        self.state = self.sim.step(action)
        self.steps += 1

        angle_deg = np.rad2deg(principal_angle(self.state.sigma_BR))
        reward, terms, terminated = compute_reward(
            angle_deg, self.prev_angle_deg, action, self.state.omega_BN_B, self.state.wheel_speeds,
            OMEGA_MAX, self.env_cfg["reward"],
            self.env_cfg.get("termination"))
        self.prev_angle_deg = angle_deg
        self.prev_action = action

        truncated = (not terminated) and self.steps >= self.max_steps
        self._frames.append(self._frame())
        info = self._info()
        info["reward_terms"] = terms
        return self._observe(), reward, terminated, truncated, info

    def _frame(self):
        """One normalized observation frame."""
        obs_cfg = self.env_cfg["observation"]
        sigma = self.state.sigma_BR
        omega = self.state.omega_BN_B

        parts = [mrp_to_quat(mrp_shadow(sigma))]
        if obs_cfg["include_rate"]:
            parts.append(omega / obs_cfg["rate_scale"])
        if obs_cfg["include_wheel_speeds"]:
            parts.append(self.state.wheel_speeds / OMEGA_MAX)
        if obs_cfg["include_prev_action"]:
            parts.append(self.prev_action)
        return np.clip(np.concatenate(parts), -OBS_BOUND, OBS_BOUND)

    def _observe(self):
        """Stacked observation, oldest frame first."""
        return np.concatenate(self._frames).astype(np.float32)

    def _info(self):
        """Physical state for evaluation, logging and the PD baseline."""
        s = self.state
        return {
            "time": s.time,
            "sigma_BR": s.sigma_BR.copy(),
            "q_BR": mrp_to_quat(mrp_shadow(s.sigma_BR)),
            "omega_BR_B": s.omega_BN_B.copy(),
            "wheel_speeds": s.wheel_speeds.copy(),
            "angle_deg": float(np.rad2deg(principal_angle(s.sigma_BR))),
        }
"""
PD baseline: provided by WP 3400 (teammate). This file is only a sample skeleton.

Interface expected by the evaluation (rl_reorientation/evaluation/monte_carlo.py):
a controller is any callable controller(obs, info) -> action in [-1, 1]^n_a.
A classical controller reads the true physical state from the env `info` dict
(sigma_BR, q_BR, omega_BR_B, wheel_speeds, ...) and returns the same normalized body torque
as the agent, action = L / env.action_scale, so both share the scaling and the wheel allocation.
"""


class PDController:
    """Sample skeleton. WP 3400 (teammate) implements the control law and the gains."""

    def __init__(self, K, P, action_scale):
        self.K = K
        self.P = P
        self.action_scale = float(action_scale)

    def __call__(self, info):
        """Normalized body torque action in [-1, 1]^3 for the state in `info`."""
        raise NotImplementedError("PD baseline: provided by WP 3400 (teammate)")

"""
PD baseline: provided by WP 3400 (teammate). This file is only a sample skeleton.

What the evaluation expects (rl_reorientation/evaluation/monte_carlo.py):
a controller is any function controller(obs, info) -> action in [-1, 1].
A classical controller reads the true state from the info dict of the environment
(sigma_BR, q_BR, omega_BR_B, wheel_speeds, ...) and returns the same normalized body torque as the agent:
action = L / env.action_scale. Then both use the same scaling and the same wheel allocation.
"""


class PDController:
    """Sample skeleton. WP 3400 (teammate) writes the control law and picks the gains"""

    def __init__(self, K, P, action_scale):
        """
        :param K:  proportional gain [Nm]
        :param P:  derivative gain [Nms]
        :param action_scale:  torque that an action of 1.0 stands for [Nm] (env.action_scale)
        """
        self.K = K
        self.P = P
        self.action_scale = float(action_scale)

    def __call__(self, info):
        """Returns the normalized body torque action in [-1, 1] for the state in info"""
        raise NotImplementedError("PD baseline: provided by WP 3400 (teammate)")

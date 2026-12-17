"""
Reward function and early termination.

The task is a rest-to-rest maneuver, so the agent has to reach the target AND stop there.
Reward terms (the weights are in configs/env.yaml):
- progress:     reward for making the error angle smaller. Over a whole episode this adds up to
                start angle - end angle, so turning back and forth doesn't earn anything
- goal:         bonus for every step at rest on the target, small time penalty for every other step
- effort:       penalty for using a lot of torque
- rate:         optional penalty on the angular rate
- termination:  big one-time penalty if the satellite spins too fast, then the episode ends

Rates are in deg/s (the simulation gives rad/s).
No wheel saturation term: Basilisk already limits the wheel speed.
"""

import numpy as np


def is_goal(angle_deg, rate_deg_s, cfg):
    """True if we are on the target and at rest"""
    return angle_deg <= cfg["goal_angle_deg"] and rate_deg_s <= cfg["goal_rate_deg_s"]


def compute_reward(angle_deg, prev_angle_deg, action, omega_BR_B, cfg, term_cfg=None):
    """
    :param angle_deg:  attitude error now [deg]
    :param prev_angle_deg:  attitude error one step before [deg]
    :param action:  (n_a,) normalized action in [-1, 1]: 3 body torques by default, N wheel torques in wheel_torque mode
    :param omega_BR_B:  angular velocity error [rad/s]
    :param cfg:  "reward" part of env.yaml
    :param term_cfg:  "termination" part of env.yaml with max_rate_deg_s already turned into a number
                      (env.term_cfg). None = the episode never ends early
    :return: total reward, dict with every term (for logging), terminated
    """
    rate_deg_s = float(np.rad2deg(np.linalg.norm(omega_BR_B)))

    progress = cfg["w_progress"] * (prev_angle_deg - angle_deg)

    if is_goal(angle_deg, rate_deg_s, cfg):
        goal = cfg["goal_bonus"]
    else:
        goal = -cfg["time_penalty"]

    effort = -cfg["w_effort"] * float(np.sum(np.abs(action)))
    rate_penalty = -cfg["w_rate"] * rate_deg_s

    # stop the episode if the satellite spins too fast
    terminated = term_cfg is not None and rate_deg_s > term_cfg["max_rate_deg_s"]
    termination = 0.0
    if terminated:
        termination = -term_cfg["penalty"]

    terms = {
        "progress": progress,
        "goal": goal,
        "effort": effort,
        "rate": rate_penalty,
        "termination": termination,
    }
    return float(sum(terms.values())), terms, terminated

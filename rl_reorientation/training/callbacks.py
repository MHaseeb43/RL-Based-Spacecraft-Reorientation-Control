"""
Training callbacks (WP 4200).

RewardTermsCallback logs every reward term to TensorBoard, so during training we can see
which part of the reward the agent actually earns (progress, goal, effort, ...).
This is what we look at when we tune the reward weights in configs/env.yaml (WP 2300).
"""

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback


class RewardTermsCallback(BaseCallback):
    """
    Adds up each reward term over one episode and logs the episode sums to TensorBoard:
    - reward_terms/<term>:     sum of that term over the episode (progress, goal, effort, rate,
                               wheel_saturation, termination; the names come from reward.py)
    - episode/success:         1 if the episode ended at rest on the target, else 0
    - episode/terminated:      1 if the episode was stopped because the satellite spun too fast, else 0
    - episode/goal_steps:      number of steps spent at rest on the target
    - episode/final_angle_deg: attitude error at the end of the episode [deg]

    The values are averaged over all episodes that finished since the last log output.
    Works with one or several parallel environments.
    """

    def __init__(self, verbose=0):
        super().__init__(verbose)
        self._sums = None         # one dict per environment: running sum of every term in the current episode
        self._goal_steps = None   # one counter per environment

    def _on_step(self):
        infos = self.locals["infos"]
        dones = self.locals["dones"]

        # create the counters the first time (one per parallel environment)
        if self._sums is None or len(self._sums) != len(infos):
            self._sums = [{} for _ in infos]
            self._goal_steps = np.zeros(len(infos), dtype=int)

        for i, info in enumerate(infos):
            terms = info.get("reward_terms")
            if terms is None:
                continue

            # add this step's terms to the running episode sums
            for name, value in terms.items():
                self._sums[i][name] = self._sums[i].get(name, 0.0) + float(value)
            at_goal = terms.get("goal", 0.0) > 0.0     # goal term is +bonus at the target, -time penalty otherwise
            if at_goal:
                self._goal_steps[i] += 1

            # episode finished -> log the sums and start counting again
            if dones[i]:
                for name, total in self._sums[i].items():
                    self.logger.record_mean(f"reward_terms/{name}", total)
                self.logger.record_mean("episode/success", float(at_goal))
                self.logger.record_mean("episode/terminated", float(terms.get("termination", 0.0) < 0.0))
                self.logger.record_mean("episode/goal_steps", float(self._goal_steps[i]))
                if "angle_deg" in info:
                    self.logger.record_mean("episode/final_angle_deg", float(info["angle_deg"]))
                self._sums[i] = {}
                self._goal_steps[i] = 0

        return True

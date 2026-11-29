"""Plug in your own controller: a plain PI speed controller with no knowledge of the vehicle.

    python -m evsim2real run -c configs/demo.yaml --controller examples/my_controller.py:SpeedPI

`requires` names the observations it reads. The pre-flight check fails if the loop cannot
supply one of them. `act` returns a pedal command in [-1, 1].
"""
import numpy as np

from evsim2real.controller import Controller


class SpeedPI(Controller):
    requires = ("speed_mps", "target_speed_mps")

    def __init__(self, kp=0.35, ki=0.08):
        self.kp, self.ki = kp, ki
        self.integral = 0.0

    def reset(self):
        self.integral = 0.0

    def act(self, obs, dt):
        error = obs["target_speed_mps"] - obs["speed_mps"]
        command = self.kp * error + self.ki * self.integral
        if abs(command) < 1.0:
            self.integral = float(np.clip(self.integral + error * dt, -15.0, 15.0))
        if obs["target_speed_mps"] < 0.1 and obs["speed_mps"] < 0.5:
            self.integral = 0.0
            return -0.3
        return float(np.clip(command, -1.0, 1.0))

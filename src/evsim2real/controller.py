"""The controller contract, a reference driver model, and the closed loop."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .physics import battery, powertrain, road_load


class Controller:
    """Return a pedal command in [-1, 1] (positive drives, negative brakes).

    `requires` lists the observation keys the controller reads; the pre-flight check verifies
    that the loop can supply every one of them.
    """

    requires: tuple = ("speed_mps", "target_speed_mps")

    def reset(self):
        pass

    def act(self, obs: dict, dt: float) -> float:
        raise NotImplementedError


class DriverController(Controller):
    """Road-load feedforward plus PI feedback on speed, with anti-windup."""

    requires = ("speed_mps", "target_speed_mps", "target_accel_mps2", "grade", "ambient_c",
                "elevation_m", "headwind_mps")

    def __init__(self, simulator, params=None, kp=0.8, ki=0.15, current_limit_a=None):
        self.simulator = simulator
        self.params = params or simulator.params()  # the controller's own idea of the vehicle
        self.kp, self.ki = kp, ki
        self.integral = 0.0
        self.current_limit_a = current_limit_a  # None: no protection (the baseline driver)
        if current_limit_a is not None:
            self.requires = self.requires + ("soc", "heater_w", "ac_w")

    def reset(self):
        self.integral = 0.0

    def act(self, obs, dt):
        p = self.params
        force = road_load.forces(obs["target_speed_mps"], obs["target_accel_mps2"], obs["grade"],
                                 obs["ambient_c"], obs["elevation_m"], obs["headwind_mps"], p)
        error = obs["target_speed_mps"] - obs["speed_mps"]
        request = float(sum(force.values())) + p["mass_kg"] * (self.kp * error + self.ki * self.integral)
        drive_max, brake_max = self.simulator.force_limits(obs["speed_mps"], p)
        command = request / (drive_max if request >= 0 else brake_max)
        limited = False
        if self.current_limit_a is not None and command > 0:
            allowed = self._largest_command_within_current(obs, dt, min(command, 1.0))
            limited, command = allowed < min(command, 1.0), allowed
        if abs(command) < 1.0 and not limited:  # integrate only while not saturated
            self.integral = float(np.clip(self.integral + error * dt, -20.0, 20.0))
        if obs["target_speed_mps"] < 0.1 and obs["speed_mps"] < 0.5:
            self.integral = 0.0
            return -0.3
        return float(np.clip(command, -1.0, 1.0))

    def _current(self, command, obs, dt):
        """Battery current this command will draw over the coming step."""
        p = self.params
        speed = obs["speed_mps"]
        drive_max, _ = self.simulator.force_limits(speed, p)
        force = command * drive_max
        resist = road_load.forces(speed, 0.0, obs["grade"], obs["ambient_c"], obs["elevation_m"],
                                  obs["headwind_mps"], p)
        accel = (force - float(resist["aero"] + resist["rolling"] + resist["gravity"])) / (
            p["mass_kg"] * p["rotating_mass_factor"])
        mean_speed = max(speed + 0.5 * accel * dt, 0.0)  # power is drawn while the car speeds up
        electric = powertrain.drive(force * mean_speed, mean_speed, p)["electric_w"]
        power = float(electric) + p["aux_w"] + p["hvac_scale"] * (obs["heater_w"] + obs["ac_w"])
        return float(battery.current_from_power(power, obs["soc"], p))

    def _largest_command_within_current(self, obs, dt, command):
        """Bisection on the pedal command so the predicted battery current stays at the limit."""
        if self._current(command, obs, dt) <= self.current_limit_a:
            return command
        low, high = 0.0, command
        for _ in range(12):
            middle = 0.5 * (low + high)
            low, high = (middle, high) if self._current(middle, obs, dt) <= self.current_limit_a else (low, middle)
        return low


def closed_loop(simulator, controller, frame, params, substeps=5):
    """Drive the simulated vehicle so that it follows the logged speed trace."""
    target = frame["speed_mps"].to_numpy(float)
    columns = {name: frame[name].to_numpy(float)
               for name in ("grade", "ambient_c", "elevation_m", "headwind_mps", "heater_w", "ac_w")}
    state = {"speed_mps": float(target[0]), "soc": float(frame["soc"].iloc[0]) if "soc" in frame else 0.8}
    controller.reset()
    dt = 1.0 / substeps
    rows = []
    for i in range(len(target)):
        nxt = target[min(i + 1, len(target) - 1)]
        env = {name: values[i] for name, values in columns.items()}
        power = current = torque = command = 0.0
        speed_at_start, soc_at_start = state["speed_mps"], state["soc"]
        for k in range(substeps):
            blend = k / substeps
            obs = {"speed_mps": state["speed_mps"], "soc": state["soc"],
                   "target_speed_mps": target[i] + (nxt - target[i]) * blend,
                   "target_accel_mps2": nxt - target[i], **env}
            command = controller.act(obs, dt)
            state = simulator.step(state, command, env, dt, params)
            power += state["batt_power_w"] / substeps
            current += state["batt_current_a"] / substeps
            torque += state["motor_torque_nm"] / substeps
        rows.append((speed_at_start, target[i], command, power, current, soc_at_start, torque))
    return pd.DataFrame(rows, columns=["speed_mps", "target_speed_mps", "command", "batt_power_w",
                                       "batt_current_a", "soc", "motor_torque_nm"])

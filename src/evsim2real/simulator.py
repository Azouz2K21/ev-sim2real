"""The simulator contract, and the physics simulator that implements it.

To plug in your own model, subclass `Simulator`, list what it reads and produces, give it
`Parameter`s, and implement `predict`. The pipeline can then check it against your logs and
tune it. Implement `step` as well to run it closed loop with a controller.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .physics import battery, powertrain, road_load
from .vehicle import Vehicle


class Simulator:
    name = "base"
    required_inputs: tuple = ()  # canonical signals read by predict()
    outputs: tuple = ("batt_power_w",)

    def __init__(self, vehicle: Vehicle):
        self.vehicle = vehicle

    def params(self, overrides=None) -> dict:
        return self.vehicle.values(overrides)

    def tunable(self) -> list:
        return self.vehicle.tunable()

    def predict(self, frame, params) -> dict:
        """Log replay: given the measured motion, return arrays named in `outputs`."""
        raise NotImplementedError

    def replay(self, frame, params) -> pd.DataFrame:
        """predict() plus battery state, integrated from the first logged state of charge."""
        out = dict(self.predict(frame, params))
        soc0 = float(frame["soc"].iloc[0]) if "soc" in frame else 0.8
        soc, current = battery.integrate_soc(out["batt_power_w"], soc0, 1.0, params)
        out["soc"] = soc
        out["batt_current_a"] = current
        out["batt_voltage_v"] = battery.ocv(soc, params) - current * params["battery_resistance_ohm"]
        return pd.DataFrame(out)

    def step(self, state: dict, command: float, env: dict, dt: float, params: dict) -> dict:
        raise NotImplementedError(f"{type(self).__name__} cannot run closed loop")


class PhysicsSimulator(Simulator):
    """Road load -> gearbox -> motor losses and regeneration -> battery."""

    name = "physics"
    required_inputs = ("speed_mps", "accel_mps2", "grade", "ambient_c", "elevation_m",
                       "headwind_mps", "heater_w", "ac_w")
    outputs = ("batt_power_w", "motor_torque_nm", "motor_loss_w", "aero_n", "rolling_n",
               "gravity_n", "inertia_n")

    def predict(self, frame, params):
        speed = np.asarray(frame["speed_mps"], float)
        force = road_load.forces(speed, frame["accel_mps2"], np.asarray(frame["grade"], float),
                                 frame["ambient_c"], frame["elevation_m"],
                                 np.asarray(frame["headwind_mps"], float), params)
        wheel_power = (force["aero"] + force["rolling"] + force["gravity"] + force["inertia"]) * speed
        drive = powertrain.drive(wheel_power, speed, params)
        hvac = np.asarray(frame["heater_w"], float) + np.asarray(frame["ac_w"], float)
        power = drive["electric_w"] + params["aux_w"] + params["hvac_scale"] * hvac
        return {"batt_power_w": np.asarray(power, float), "motor_torque_nm": drive["torque_nm"],
                "motor_loss_w": drive["loss_w"], **{f"{k}_n": np.asarray(v, float) for k, v in force.items()}}

    def force_limits(self, speed, params):
        """Largest drive and brake force available at the wheels."""
        torque_force = (params["max_motor_torque_nm"] * params["gear_ratio"]
                        * params["driveline_eff"] / params["wheel_radius_m"])
        power_force = params["max_motor_power_w"] / max(speed, 1.0)
        return min(torque_force, power_force), params["max_brake_force_n"]

    def step(self, state, command, env, dt, params):
        speed, soc = state["speed_mps"], state["soc"]
        drive_max, brake_max = self.force_limits(speed, params)
        command = float(np.clip(command, -1.0, 1.0))
        wheel_force = command * (drive_max if command >= 0 else brake_max)
        force = road_load.forces(speed, 0.0, env["grade"], env["ambient_c"], env["elevation_m"],
                                 env["headwind_mps"], params)
        resist = float(force["aero"] + force["rolling"] + force["gravity"])
        accel = (wheel_force - resist) / (params["mass_kg"] * params["rotating_mass_factor"])
        new_speed = max(0.0, speed + accel * dt)
        if speed <= 0.0 and command <= 0.0:
            new_speed = 0.0  # held on the brake
        mean_speed = 0.5 * (speed + new_speed)
        drive = powertrain.drive(wheel_force * mean_speed, mean_speed, params)
        power = (float(drive["electric_w"]) + params["aux_w"]
                 + params["hvac_scale"] * (env["heater_w"] + env["ac_w"]))
        current = float(battery.current_from_power(power, soc, params))
        return {"speed_mps": new_speed, "accel_mps2": (new_speed - speed) / dt,
                "soc": soc - current * dt / (3600.0 * params["capacity_ah"]),
                "batt_power_w": power, "batt_current_a": current,
                "motor_torque_nm": float(drive["torque_nm"])}

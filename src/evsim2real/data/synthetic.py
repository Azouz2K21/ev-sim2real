"""Invented drives with known true parameters.

Used to test the pipeline itself: if it cannot recover parameters that we chose, from data
that we generated, its results on real logs mean nothing.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..physics import battery
from .trips import Trip, add_acceleration


def drive_cycle(rng, seconds):
    """Stop-and-go speed trace with realistic acceleration limits."""
    speed, target, out = 0.0, 0.0, np.empty(seconds)
    hold = 0
    for i in range(seconds):
        if hold <= 0:
            target = float(rng.choice([0.0, 8.0, 13.0, 18.0, 28.0], p=[0.18, 0.2, 0.3, 0.2, 0.12]))
            hold = int(rng.integers(12, 60))
        hold -= 1
        speed = max(0.0, speed + float(np.clip(target - speed, -1.8, 1.2)) + rng.normal(0, 0.05) * (speed > 0.5))
        out[i] = speed
    return out


def make_trips(simulator, truth: dict, count=40, seconds=600, seed=0, lag_s=0.0,
               current_noise_a=0.8, voltage_noise_v=0.4, vehicle_id="10"):
    """Generate trips whose battery signals come from `simulator` with parameters `truth`.

    `lag_s` delays the electrical channels, as a real logger does.
    """
    rng = np.random.default_rng(seed)
    params = simulator.params(truth)
    trips = []
    for number in range(count):
        speed = drive_cycle(rng, seconds)
        ambient = float(rng.uniform(-12, 32))
        hill = np.cumsum(rng.normal(0, 0.004, seconds))
        grade = np.clip(hill - np.linspace(hill[0], hill[-1], seconds), -0.06, 0.06)
        cold = ambient < 8
        frame = pd.DataFrame({
            "time_s": np.arange(seconds, dtype=float), "speed_mps": speed, "grade": grade,
            "elevation_m": 250 + np.cumsum(grade * speed), "ambient_c": ambient,
            "headwind_mps": 0.0,
            "heater_w": float(rng.choice([0, 1000, 2500])) if cold else 0.0,
            "ac_w": float(rng.choice([0, 400, 900])) if ambient > 20 else 0.0,
        })
        add_acceleration(frame)
        power = simulator.predict(frame, params)["batt_power_w"]
        soc0 = float(rng.uniform(0.55, 0.95))
        soc, current = battery.integrate_soc(power, soc0, 1.0, params)
        voltage = battery.ocv(soc, params) - current * params["battery_resistance_ohm"]
        index = np.arange(seconds, dtype=float)
        current = np.interp(index - lag_s, index, current) + rng.normal(0, current_noise_a, seconds)
        voltage = np.interp(index - lag_s, index, voltage) + rng.normal(0, voltage_noise_v, seconds)
        frame["batt_current_a"] = current
        frame["batt_voltage_v"] = voltage
        frame["batt_power_w"] = current * voltage
        frame["soc"] = soc
        trips.append(Trip(f"synthetic-{number:03d}", vehicle_id, float(number), frame,
                          {"dataset": "synthetic", "assumed": []}))
    return trips


# What the synthetic vehicle really is. Deliberately different from the profile's priors.
TRUTH = {"cda_m2": 0.70, "crr": 0.0105, "crr_temp_coeff": 0.008, "loss_constant_w": 250.0,
         "loss_copper_w_per_nm2": 0.15, "regen_fraction": 0.70, "aux_w": 420.0, "hvac_scale": 1.12,
         "capacity_ah": 55.0, "battery_resistance_ohm": 0.10}

"""Plug in your own model: a deliberately simpler EV simulator with its own parameters.

    python -m evsim2real run -c configs/demo.yaml --simulator examples/my_simulator.py:ConstantEfficiency

What a simulator must provide:
  required_inputs  signals read from the log (the pre-flight check verifies they exist)
  outputs          must include "batt_power_w"
  params()         a dict of all values; the pipeline passes fitted values back as overrides
  tunable()        the Parameters the pipeline is allowed to adjust, with bounds and priors
  predict()        battery power for the logged motion
Add step() and force_limits() as well to run it closed loop with a controller.
"""
import numpy as np

from evsim2real.simulator import Simulator
from evsim2real.vehicle import Parameter


class ConstantEfficiency(Simulator):
    """One drive efficiency, one regeneration efficiency, no motor loss map."""

    name = "constant-efficiency"
    required_inputs = ("speed_mps", "accel_mps2", "grade", "ambient_c", "heater_w", "ac_w")
    outputs = ("batt_power_w",)

    PARAMETERS = (
        Parameter("eta_drive", 0.85, 0.60, 0.98, 0.06, tunable=True, source="typical EV"),
        Parameter("eta_regen", 0.60, 0.20, 0.95, 0.15, tunable=True, source="typical EV"),
        Parameter("base_load_w", 400.0, 0.0, 2000.0, 300.0, "W", tunable=True, source="guess"),
        Parameter("drag_area", 0.66, 0.45, 0.90, 0.06, "m^2", tunable=True, source="published Cd x area"),
        Parameter("rolling", 0.010, 0.006, 0.018, 0.002, tunable=True, source="typical tyre"),
    )

    def tunable(self):
        return list(self.PARAMETERS)

    def params(self, overrides=None):
        values = {**self.vehicle.values(), **{p.name: p.value for p in self.PARAMETERS}}
        values.update(overrides or {})
        return values

    def predict(self, frame, p):
        speed = np.asarray(frame["speed_mps"], float)
        grade = np.asarray(frame["grade"], float)
        angle = np.arctan(grade)
        density = 101325.0 / (287.05 * (np.asarray(frame["ambient_c"], float) + 273.15))
        force = (0.5 * density * p["drag_area"] * speed**2
                 + p["mass_kg"] * 9.80665 * (p["rolling"] * np.cos(angle) * (speed > 0.1) + np.sin(angle))
                 + p["mass_kg"] * np.asarray(frame["accel_mps2"], float))
        wheel = force * speed
        electric = np.where(wheel >= 0, wheel / p["eta_drive"], wheel * p["eta_regen"])
        hvac = np.asarray(frame["heater_w"], float) + np.asarray(frame["ac_w"], float)
        return {"batt_power_w": electric + p["base_load_w"] + hvac}

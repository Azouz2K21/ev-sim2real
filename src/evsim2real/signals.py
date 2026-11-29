"""The one vocabulary shared by logs, simulators, controllers and scenarios.

Every signal has a fixed name, unit and plausible physical range. Adapters convert into these
units on the way in; the pre-flight checks enforce them. Sign convention: battery current and
power are positive when the battery is discharging.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Signal:
    name: str
    unit: str
    low: float
    high: float
    description: str


_SIGNALS = (
    Signal("time_s", "s", 0.0, 1e7, "time from trip start"),
    Signal("speed_mps", "m/s", 0.0, 70.0, "vehicle speed"),
    Signal("accel_mps2", "m/s^2", -12.0, 8.0, "longitudinal acceleration"),
    Signal("grade", "rise/run", -0.30, 0.30, "road grade, positive uphill"),
    Signal("elevation_m", "m", -450.0, 5000.0, "road elevation"),
    Signal("headwind_mps", "m/s", -30.0, 30.0, "wind against the direction of travel"),
    Signal("ambient_c", "degC", -40.0, 55.0, "outside air temperature"),
    Signal("batt_current_a", "A", -400.0, 600.0, "HV battery current, discharge positive"),
    Signal("batt_voltage_v", "V", 200.0, 900.0, "HV battery terminal voltage"),
    Signal("batt_power_w", "W", -120e3, 250e3, "HV battery power, discharge positive"),
    Signal("soc", "fraction", 0.0, 1.02, "state of charge"),
    Signal("heater_w", "W", 0.0, 10e3, "cabin heater power"),
    Signal("ac_w", "W", 0.0, 10e3, "air-conditioning power"),
    Signal("aux_w", "W", -2e3, 20e3, "measured high-voltage auxiliary power"),
    Signal("motor_temp_c", "degC", -40.0, 220.0, "motor stator temperature"),
    Signal("rotor_temp_c", "degC", -40.0, 220.0, "motor rotor temperature"),
    Signal("batt_temp_c", "degC", -40.0, 80.0, "battery pack temperature"),
    Signal("motor_coolant_c", "degC", -40.0, 120.0, "coolant entering the inverter and motor"),
    Signal("batt_coolant_c", "degC", -40.0, 80.0, "coolant entering the battery"),
)

SIGNALS = {s.name: s for s in _SIGNALS}

# (from_unit, to_unit): (scale, offset)  ->  value_to = value_from * scale + offset
_CONVERSIONS = {
    ("km/h", "m/s"): (1 / 3.6, 0.0),
    ("mph", "m/s"): (0.44704, 0.0),
    ("kW", "W"): (1000.0, 0.0),
    ("%", "fraction"): (0.01, 0.0),
    ("%", "rise/run"): (0.01, 0.0),
    ("degF", "degC"): (5 / 9, -160 / 9),
    ("K", "degC"): (1.0, -273.15),
    ("ms", "s"): (1e-3, 0.0),
    ("ft", "m"): (0.3048, 0.0),
    ("g", "m/s^2"): (9.80665, 0.0),
}


def convert(values, from_unit: str, to_unit: str):
    """Convert between units; raises if the pair is unknown rather than passing data through."""
    if from_unit == to_unit:
        return values
    try:
        scale, offset = _CONVERSIONS[(from_unit, to_unit)]
    except KeyError:
        raise ValueError(f"no conversion from {from_unit!r} to {to_unit!r}") from None
    return values * scale + offset

"""Forces at the wheels: aerodynamic drag, rolling friction, gravity and inertia."""
from __future__ import annotations

import numpy as np

G = 9.80665
R_AIR = 287.05  # J/(kg K)


def air_density(ambient_c, elevation_m):
    """Ideal-gas density with the standard-atmosphere pressure at the given elevation."""
    pressure = 101325.0 * (1.0 - 2.25577e-5 * np.asarray(elevation_m, float)) ** 5.25588
    return pressure / (R_AIR * (np.asarray(ambient_c, float) + 273.15))


def forces(speed, accel, grade, ambient_c, elevation_m, headwind, p):
    """Return each road-load force in newtons (positive opposes forward motion)."""
    speed = np.asarray(speed, float)
    theta = np.arctan(grade)
    air_speed = speed + headwind
    aero = 0.5 * air_density(ambient_c, elevation_m) * p["cda_m2"] * air_speed * np.abs(air_speed)
    # tyres (and cold gearbox oil) drag more below 20 C and less above it
    temperature = np.maximum(1.0 + p["crr_temp_coeff"] * (20.0 - np.asarray(ambient_c, float)), 0.7)
    moving = np.clip(speed / 0.5, 0.0, 1.0)  # fades friction out at standstill
    rolling = p["mass_kg"] * G * p["crr"] * temperature * np.cos(theta) * moving
    gravity = p["mass_kg"] * G * np.sin(theta)
    inertia = p["mass_kg"] * p["rotating_mass_factor"] * np.asarray(accel, float)
    return {"aero": aero, "rolling": rolling, "gravity": gravity, "inertia": inertia}

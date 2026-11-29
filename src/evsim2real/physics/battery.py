"""Equivalent-circuit battery: open-circuit voltage curve plus one series resistance."""
from __future__ import annotations

import numpy as np
from scipy.optimize import lsq_linear


def ocv(soc, p):
    return np.interp(soc, p["ocv_soc"], p["ocv_v"])


def current_from_power(power, soc, p):
    """Solve  power = (OCV - I R) I  for the current (discharge positive)."""
    e = ocv(soc, p)
    r = p["battery_resistance_ohm"]
    discriminant = np.maximum(e * e - 4.0 * r * np.asarray(power, float), 0.0)
    return (e - np.sqrt(discriminant)) / (2.0 * r)


def integrate_soc(power, soc0, dt, p):
    """Coulomb counting. `dt` is a scalar or an array of step lengths in seconds."""
    power = np.asarray(power, float)
    dt = np.broadcast_to(dt, power.shape)
    soc = np.empty_like(power)
    current = np.empty_like(power)
    level = float(soc0)
    for i in range(len(power)):
        current[i] = current_from_power(power[i], level, p)
        soc[i] = level
        level -= current[i] * dt[i] / (3600.0 * p["capacity_ah"])
    return soc, current


def fit_voltage_model(soc, current, voltage, knots=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0)):
    """Least-squares OCV curve (forced non-decreasing) and resistance from logged V, I, SoC."""
    soc, current, voltage = (np.asarray(a, float) for a in (soc, current, voltage))
    knots = np.asarray(knots, float)
    # Hat-function basis, then cumulative form so that "non-decreasing" becomes simple bounds.
    hats = np.stack([np.interp(soc, knots, row) for row in np.eye(len(knots))], axis=1)
    cumulative = np.cumsum(hats[:, ::-1], axis=1)[:, ::-1]
    design = np.column_stack([cumulative, -current])
    lower = np.concatenate([[0.0], np.zeros(len(knots) - 1), [0.0]])
    # A very light pull of each step towards zero: where the logs never visit a charge level,
    # the curve stays flat instead of taking an arbitrary value.
    smooth = 0.3 * np.eye(len(knots) + 1)[1:len(knots)]
    solution = lsq_linear(np.vstack([design, smooth]), np.concatenate([voltage, np.zeros(len(smooth))]),
                          bounds=(lower, np.full(len(knots) + 1, np.inf))).x
    curve = np.cumsum(solution[:-1])
    resistance = float(max(solution[-1], 1e-3))
    predicted = np.interp(soc, knots, curve) - current * resistance
    return {"ocv_soc": knots.tolist(), "ocv_v": curve.tolist(), "battery_resistance_ohm": resistance,
            "rmse_v": float(np.sqrt(np.mean((predicted - voltage) ** 2)))}


def estimate_capacity(trips, min_soc_drop=0.10):
    """Capacity from coulomb counting: charge drawn divided by the change in reported SoC."""
    estimates = []
    for trip in trips:
        frame = trip.frame
        drop = frame["soc"].iloc[0] - frame["soc"].iloc[-1]
        if drop >= min_soc_drop:
            dt = np.diff(frame["time_s"].to_numpy(), append=frame["time_s"].iloc[-1])
            charge_ah = float(np.sum(frame["batt_current_a"].to_numpy() * dt)) / 3600.0
            estimates.append(charge_ah / drop)
    if not estimates:
        return None
    return {"capacity_ah": float(np.median(estimates)), "trips_used": len(estimates),
            "p10_ah": float(np.percentile(estimates, 10)), "p90_ah": float(np.percentile(estimates, 90))}

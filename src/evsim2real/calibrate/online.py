"""Keep adjusting the parameters as new trips arrive (a Kalman filter on the parameters).

For each trip, in time order:
  1. predict it with the parameters known *before* it (an honest out-of-sample error);
  2. add process noise to the covariance, which lets parameters drift with tyres, season, wear;
  3. update mean and covariance from that trip's residuals.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..data.alignment import Delay
from .fit import TARGET, huber, required_columns, residuals, stack


def _jacobian(function, theta, step, low, high):
    base = function(theta)
    columns = []
    for i, h in enumerate(step):
        shifted = theta.copy()
        shifted[i] = theta[i] + h if theta[i] + h <= high[i] else theta[i] - h
        columns.append((function(shifted) - base) / (shifted[i] - theta[i]))
    return base, np.column_stack(columns)


def energy_wh(power_w):
    return float(np.sum(power_w)) / 3600.0


def track(simulator, trips, start, drift=0.05, fixed=None):
    """Run the filter from a batch fit `start`. `drift` is the per-trip process noise, as a
    fraction of each parameter's prior standard deviation. Returns (history, theta, covariance)."""
    fixed = dict(fixed or {})
    names = start.names
    tunable = {p.name: p for p in simulator.tunable()}
    low = np.array([tunable[n].low for n in names])
    high = np.array([tunable[n].high for n in names])
    prior_std = np.array([start.prior_std[n] for n in names])
    theta = start.theta().copy()
    initial = theta.copy()
    covariance = start.covariance.copy()
    process = np.diag((drift * prior_std) ** 2)
    sigma, tau = start.noise_sigma_w, start.noise_tau_s
    # each sample carries less information than it seems: correlated in time, and trips differ
    discount = np.sqrt(tau * start.design_effect)
    history = []
    for trip in sorted(trips, key=lambda t: (t.start_day, t.trip_id)):
        data = stack([trip], required_columns(simulator))
        shift = Delay([trip])
        measured = energy_wh(data[TARGET])

        def weighted(candidate):
            z = residuals(simulator, data, names, candidate, fixed, shift) / sigma
            return huber(z) / discount

        raw = residuals(simulator, data, names, theta, fixed, shift)
        static = residuals(simulator, data, names, initial, fixed, shift)
        scale = max(abs(measured), 200.0)
        record = {"trip_id": trip.trip_id, "vehicle_id": trip.vehicle_id, "day": trip.start_day,
                  "ambient_c": float(trip.frame["ambient_c"].mean()),
                  "energy_error_pct": 100 * energy_wh(raw) / scale,
                  "static_energy_error_pct": 100 * energy_wh(static) / scale,
                  # this trip's mean error against how much trip means normally scatter
                  "bias_z": float(raw.mean() / np.sqrt(start.trip_bias_w ** 2 + sigma ** 2 * tau / len(raw)))}

        predicted_covariance = covariance + process
        base, jacobian = _jacobian(weighted, theta, 0.05 * prior_std, low, high)
        information = np.linalg.inv(predicted_covariance) + jacobian.T @ jacobian
        covariance = np.linalg.inv(information)
        theta = np.clip(theta - covariance @ jacobian.T @ base, low, high)
        record.update({name: float(value) for name, value in zip(names, theta)})
        record.update({f"{name}_std": float(np.sqrt(covariance[i, i])) for i, name in enumerate(names)})
        history.append(record)
    return pd.DataFrame(history), theta, covariance

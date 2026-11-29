"""Estimate the delay between motion signals and electrical signals, and allow for it.

Speed and battery current come from different control units and are polled at different times.
Even a fraction of a second matters: it smears every acceleration peak and biases a fit.

The logs are never altered. Shifting a measurement by a fraction of a sample means
interpolating it, which flattens its peaks and biases the losses and regeneration fitted from
them (the synthetic test shows by how much). Instead the *model's* output is delayed, so it
passes through the same operation the logged signal did.
"""
from __future__ import annotations

import numpy as np

from .trips import Trip


def delay(values, lag_s):
    """What a log running `lag_s` seconds late would record for this 1 Hz signal."""
    values = np.asarray(values, float)
    if not lag_s:
        return values
    index = np.arange(len(values), dtype=float)
    return np.interp(index - lag_s, index, values)


class Delay:
    """delay() for several trips stacked end to end, never mixing samples across trips."""

    def __init__(self, trips):
        positions, start = [], 0
        for trip in trips:
            n = len(trip.frame)
            positions.append(start + np.clip(np.arange(n) - trip.meta.get("lag_s", 0.0), 0, n - 1))
            start += n
        self.positions = np.concatenate(positions)
        self.index = np.arange(start, dtype=float)

    def __call__(self, values):
        return np.interp(self.positions, self.index, np.asarray(values, float))


def estimate_lag(simulator, trips, params=None, lags=np.round(np.arange(-3.0, 3.01, 0.1), 2)):
    """Delay that maximises correlation between modelled and logged battery power.

    Positive means the electrical log is late. The untuned model is enough: correlation does
    not depend on getting the magnitude right.
    """
    params = params or simulator.params()
    pairs = [(simulator.predict(t.frame, params)["batt_power_w"], t.frame["batt_power_w"].to_numpy(float))
             for t in trips]
    logged = np.concatenate([m[3:-3] for _, m in pairs])
    scores = [np.corrcoef(np.concatenate([delay(p, lag)[3:-3] for p, _ in pairs]), logged)[0, 1]
              for lag in lags]
    best = int(np.argmax(scores))
    zero = int(np.argmin(np.abs(lags)))
    return {"lag_s": float(lags[best]), "correlation": float(scores[best]),
            "correlation_uncorrected": float(scores[zero]),
            "lags_s": [float(v) for v in lags], "scores": [float(v) for v in scores]}


def with_lag(trips, lag_s):
    """Copies of the trips that remember their delay. The signals themselves are unchanged."""
    return [Trip(t.trip_id, t.vehicle_id, t.start_day, t.frame, {**t.meta, "lag_s": float(lag_s)})
            for t in trips]

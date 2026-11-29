"""Prediction intervals that account for everything the model does not capture.

Split conformal prediction: measure the errors on validation trips, take the quantile that
covers 90 % of them, and attach that width to new predictions. No noise distribution is
assumed. Whether the coverage actually holds is then checked on the later test trips.
"""
from __future__ import annotations

import numpy as np

from ..calibrate.fit import TARGET


def _quantile(scores, level):
    """Finite-sample corrected quantile used by split conformal prediction."""
    n = len(scores)
    return float(np.quantile(scores, min(np.ceil((n + 1) * level) / n, 1.0)))


class Intervals:
    def __init__(self, level=0.90, bins=6, floor_wh=200.0):
        self.level, self.bins, self.floor_wh = level, bins, floor_wh

    def fit(self, trips, power_by_trip):
        predicted = np.concatenate([power_by_trip[t.trip_id] for t in trips])
        error = np.abs(np.concatenate([t.frame[TARGET].to_numpy(float) for t in trips]) - predicted)
        # noise grows with load, so each load band gets its own width
        self.edges = np.quantile(predicted, np.linspace(0, 1, self.bins + 1))[1:-1]
        band = np.digitize(predicted, self.edges)
        self.half_width_w = np.array([_quantile(error[band == i], self.level) for i in range(self.bins)])
        scores = [abs(t.frame[TARGET].sum() - power_by_trip[t.trip_id].sum()) / 3600.0
                  / (abs(power_by_trip[t.trip_id].sum()) / 3600.0 + self.floor_wh) for t in trips]
        self.energy_score = _quantile(np.array(scores), self.level)
        return self

    def power_band(self, power):
        width = self.half_width_w[np.digitize(power, self.edges)]
        return power - width, power + width

    def energy_band_wh(self, power):
        energy = float(np.sum(power)) / 3600.0
        width = self.energy_score * (abs(energy) + self.floor_wh)
        return energy - width, energy + width

    def coverage(self, trips, power_by_trip):
        inside_samples, total_samples, inside_trips = 0, 0, 0
        for t in trips:
            logged = t.frame[TARGET].to_numpy(float)
            low, high = self.power_band(power_by_trip[t.trip_id])
            inside_samples += int(np.sum((logged >= low) & (logged <= high)))
            total_samples += len(logged)
            a, b = self.energy_band_wh(power_by_trip[t.trip_id])
            inside_trips += int(a <= logged.sum() / 3600.0 <= b)
        return {"target": self.level, "power_samples_covered": inside_samples / total_samples,
                "trip_energies_covered": inside_trips / len(trips),
                "energy_half_width_pct": 100 * self.energy_score}

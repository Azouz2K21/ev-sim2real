"""Hybrid model: physics plus a bounded, guarded machine-learned correction.

The network of physics stays in charge. A gradient-boosted model learns only what is left
over (logged minus physics), its correction is capped, and wherever an input falls outside
the range seen in training the correction is switched off and physics answers alone.
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from ..calibrate.fit import TARGET
from ..data.alignment import delay

FEATURES = ("speed_mps", "accel_mps2", "grade", "ambient_c", "soc0", "heater_w", "ac_w", "physics_w")
GUARDED = ("speed_mps", "accel_mps2", "grade", "ambient_c")  # extrapolation switches the correction off


class ResidualModel:
    def __init__(self, simulator, params, seed=0):
        self.simulator = simulator
        self.params = params
        self.seed = seed
        self.model = None

    def _features(self, frame, lag_s):
        # inputs and physics are delayed together, so the model learns on the log's time base
        physics = delay(self.simulator.predict(frame, self.params)[TARGET], lag_s)
        columns = {name: delay(frame[name], lag_s) for name in FEATURES[:4] + ("heater_w", "ac_w")}
        # starting charge only: it is known when a trip begins, later values are what we predict
        columns["soc0"] = np.full(len(frame), float(frame["soc"].iloc[0]) if "soc" in frame else 0.8)
        columns["physics_w"] = physics
        return np.column_stack([columns[n] for n in FEATURES]), physics

    def _dataset(self, trips):
        parts = [self._features(t.frame, t.meta.get("lag_s", 0.0)) for t in trips]
        x = np.concatenate([p[0] for p in parts])
        y = np.concatenate([t.frame[TARGET].to_numpy(float) - p[1] for t, p in zip(trips, parts)])
        return x, y

    def fit(self, train, validation, max_iterations=400):
        x, y = self._dataset(train)
        limit = float(np.percentile(np.abs(y), 95))
        y = np.clip(y, -3 * limit, 3 * limit)  # glitches must not be learned
        model = HistGradientBoostingRegressor(learning_rate=0.03, max_iter=max_iterations, max_depth=4,
                                              min_samples_leaf=400, l2_regularization=1.0,
                                              early_stopping=False, random_state=self.seed)
        model.fit(x, y)
        vx, vy = self._dataset(validation)
        errors = [float(np.mean((vy - p) ** 2)) for p in model.staged_predict(vx)]
        best = int(np.argmin(errors)) + 1
        useful = errors[best - 1] < float(np.mean(vy ** 2))
        self.model = model.set_params(max_iter=best).fit(x, y)
        self.limit_w = limit if useful else 0.0  # no gain on unseen trips: physics answers alone
        positions = [FEATURES.index(n) for n in GUARDED]
        self.low = {i: float(np.percentile(x[:, i], 0.5)) for i in positions}
        self.high = {i: float(np.percentile(x[:, i], 99.5)) for i in positions}
        self.report = {"iterations": best, "correction_limit_w": limit, "improves_validation": bool(useful),
                       "validation_rmse_physics_w": float(np.sqrt(np.mean(vy ** 2))),
                       "validation_rmse_hybrid_w": float(np.sqrt(errors[best - 1] if useful else np.mean(vy ** 2)))}
        return self

    def predict(self, frame, lag_s=0.0):
        """Return (power_w, correction_w, inside_envelope) on the time base of a log `lag_s` late."""
        x, physics = self._features(frame, lag_s)
        inside = np.ones(len(x), dtype=bool)
        for i in self.low:
            inside &= (x[:, i] >= self.low[i]) & (x[:, i] <= self.high[i])
        correction = np.clip(self.model.predict(x), -self.limit_w, self.limit_w)
        correction = np.where(inside, correction, 0.0)
        return physics + correction, correction, inside

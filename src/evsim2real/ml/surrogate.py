"""A fast stand-in for the closed-loop simulation, used to screen huge numbers of scenarios.

The surrogate only ever proposes. Every scenario it flags is re-run with the full physics
simulation before it is reported.
"""
from __future__ import annotations

import time

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from scipy.stats import qmc

from .scenarios import SEARCH_SPACE, run_scenario

OUTPUTS = ("tracking_p95_mps", "peak_current_a", "soc_end", "wh_per_km")


def _sample(n, seed):
    low, high = np.array(list(SEARCH_SPACE.values())).T
    return qmc.scale(qmc.LatinHypercube(len(SEARCH_SPACE), seed=seed).random(n), low, high)


def build(base_frame, simulator, controller, params, train=320, test=80, select=40, seed=0):
    x = _sample(train + select + test, seed)
    started = time.perf_counter()
    outcomes = [run_scenario(row, base_frame, simulator, controller, params) for row in x]
    full_seconds = (time.perf_counter() - started) / len(x)
    y = np.array([[o[k] for k in OUTPUTS] for o in outcomes])

    x_scale, y_scale = StandardScaler().fit(x[:train]), StandardScaler().fit(y[:train])
    candidates = {
        "neural network": MLPRegressor(hidden_layer_sizes=(64, 64), activation="tanh", solver="lbfgs", alpha=1e-3,
                                       max_iter=3000, random_state=seed),
    }
    network = candidates["neural network"].fit(x_scale.transform(x[:train]), y_scale.transform(y[:train]))
    boosted = [HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, min_samples_leaf=8,
                                             random_state=seed).fit(x[:train], y[:train, i])
               for i in range(len(OUTPUTS))]
    predictors = {
        "neural network": lambda a: y_scale.inverse_transform(network.predict(x_scale.transform(a))),
        "gradient boosting": lambda a: np.column_stack([m.predict(a) for m in boosted]),
    }
    def r2(predict, rows):
        error = predict(x[rows]) - y[rows]
        return 1 - np.mean(error ** 2, axis=0) / np.var(y[rows], axis=0)

    # the model is chosen on one set of runs and scored on another it played no part in
    choosing, held = slice(train, train + select), slice(train + select, None)
    best = max(predictors, key=lambda n: float(np.mean(r2(predictors[n], choosing))))
    predict = predictors[best]
    held_x, held_y = x[held], y[held]
    scores = r2(predict, held)

    big = _sample(100_000, seed + 1)
    started = time.perf_counter()
    big_prediction = predict(big)
    fast_seconds = (time.perf_counter() - started) / len(big)
    error = predict(held_x) - held_y
    report = {
        "model": best, "training_runs": train, "selection_runs": select, "test_runs": test,
        "r2": {k: float(v) for k, v in zip(OUTPUTS, scores)},
        "mae": {k: float(v) for k, v in zip(OUTPUTS, np.mean(np.abs(error), axis=0))},
        "full_simulation_ms": 1000 * full_seconds, "surrogate_ms": 1000 * fast_seconds,
        "speedup": full_seconds / fast_seconds, "screened": len(big),
    }
    return predict, big, big_prediction, report


def screen_and_confirm(requirement, big_x, big_prediction, base_frame, simulator, controller, params, top=10):
    """Take the surrogate's worst candidates and re-run them with the full simulation."""
    column = OUTPUTS.index(requirement.measure)
    order = np.argsort(big_prediction[:, column])
    worst = order[-top:] if requirement.sense == "max" else order[:top]
    confirmed = [run_scenario(big_x[i], base_frame, simulator, controller, params) for i in worst]
    margins = [requirement.margin(o) for o in confirmed]
    best = int(np.argmax(margins))
    return {"requirement": requirement.name, "candidates_confirmed": top,
            "violations_confirmed": int(np.sum(np.array(margins) > 0)),
            "worst_confirmed": confirmed[best][requirement.measure], "limit": requirement.limit,
            "unit": requirement.unit}

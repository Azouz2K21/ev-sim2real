"""Scenarios the logs rarely or never contain.

Two different tools:
  * rare_scenarios  learns the joint distribution of real trip conditions (Gaussian mixture),
                    asks for unlikely combinations, builds drives for them, and keeps only
                    the drives that measure as rare;
  * falsify         searches deliberately for conditions that break a requirement when the
                    controller drives the simulator.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution
from sklearn.mixture import GaussianMixture

from ..controller import closed_loop

DESCRIPTORS = ("mean_speed_mps", "p95_speed_mps", "rms_accel_mps2", "mean_abs_grade",
               "ambient_c", "hvac_w", "distance_km")
PHYSICAL = {"mean_speed_mps": (1, 33), "p95_speed_mps": (3, 40), "rms_accel_mps2": (0.1, 1.6),
            "mean_abs_grade": (0, 0.08), "ambient_c": (-30, 45), "hvac_w": (0, 6000),
            "distance_km": (2, 80)}


def describe_frame(f):
    return {"mean_speed_mps": f["speed_mps"].mean(), "p95_speed_mps": f["speed_mps"].quantile(0.95),
            "rms_accel_mps2": float(np.sqrt(np.mean(f["accel_mps2"] ** 2))),
            "mean_abs_grade": f["grade"].abs().mean(), "ambient_c": f["ambient_c"].mean(),
            "hvac_w": (f["heater_w"] + f["ac_w"]).mean(), "distance_km": f["speed_mps"].sum() / 1000}


def describe_trip(trip):
    return describe_frame(trip.frame)


def _plausible(values):
    """Row mask for descriptor vectors that a car and a road could actually produce."""
    values = np.atleast_2d(values)
    inside = np.all([(values[:, i] >= PHYSICAL[n][0]) & (values[:, i] <= PHYSICAL[n][1])
                     for i, n in enumerate(DESCRIPTORS)], axis=0)
    return inside & (values[:, 1] >= values[:, 0])


def rare_scenarios(trips, count=12, percentile=1.0, seed=0, attempts=500):
    """Return (descriptors, drives, info) for drives rarer than the given percentile of real trips.

    A drive built to a request rarely matches it exactly, so rarity is judged on the finished
    drive, not on what was asked for.
    """
    described = pd.DataFrame([describe_trip(t) for t in trips])[list(DESCRIPTORS)]
    mean, std = described.mean().to_numpy(), described.std().to_numpy() + 1e-9
    z = (described.to_numpy() - mean) / std
    fits = [GaussianMixture(n_components=k, covariance_type="full", reg_covar=1e-2, random_state=seed).fit(z)
            for k in range(1, 6)]
    mixture = min(fits, key=lambda m: m.bic(z))
    threshold = np.percentile(mixture.score_samples(z), percentile)

    rng = np.random.default_rng(seed)
    component = rng.choice(mixture.n_components, 60000, p=mixture.weights_)
    samples = np.empty((len(component), z.shape[1]))
    for k in range(mixture.n_components):  # same shape as the data, inflated to reach the tails
        mask = component == k
        samples[mask] = rng.multivariate_normal(mixture.means_[k], 2.5 * mixture.covariances_[k], mask.sum())
    requests = samples[_plausible(samples * std + mean) & (mixture.score_samples(samples) < threshold)]

    found, drives = [], []
    for i in rng.permutation(len(requests))[:attempts]:
        drive = materialise(dict(zip(DESCRIPTORS, requests[i] * std + mean)), trips, described)
        achieved = np.array([describe_frame(drive)[n] for n in DESCRIPTORS], float)
        scaled = (achieved - mean) / std
        if _plausible(achieved)[0] and mixture.score_samples(scaled[None])[0] < threshold:
            found.append(scaled)
            drives.append(drive)
    info = {"components": mixture.n_components, "requested": int(min(attempts, len(requests))),
            "verified_rare": len(found), "log_density_threshold": float(threshold),
            "log_density": []}
    if not found:
        return pd.DataFrame(columns=DESCRIPTORS), [], info
    pool = np.array(found)
    chosen = [int(np.argmax(np.linalg.norm(pool, axis=1)))]
    while len(chosen) < min(count, len(pool)):  # farthest-point sampling keeps the set diverse
        distance = np.min([np.linalg.norm(pool - pool[i], axis=1) for i in chosen], axis=0)
        chosen.append(int(np.argmax(distance)))
    info["log_density"] = mixture.score_samples(pool[chosen]).tolist()
    return pd.DataFrame(pool[chosen] * std + mean, columns=DESCRIPTORS), [drives[i] for i in chosen], info


def materialise(descriptor, trips, described=None):
    """Turn a descriptor vector into a drivable time series by bending the most similar real trip."""
    if described is None:
        described = pd.DataFrame([describe_trip(t) for t in trips])
    scale = described.std() + 1e-9
    keys = ["mean_speed_mps", "rms_accel_mps2", "distance_km"]
    nearest = int(np.argmin(sum(((described[k] - descriptor[k]) / scale[k]) ** 2 for k in keys)))
    frame = trips[nearest].frame.copy()
    factor = np.clip(descriptor["mean_speed_mps"] / max(frame["speed_mps"].mean(), 0.5), 0.5, 2.0)
    frame["speed_mps"] = np.clip(frame["speed_mps"] * factor, 0, 40)
    frame["accel_mps2"] = np.gradient(frame["speed_mps"])
    direction = np.sign(frame["grade"].mean()) or 1.0
    frame["grade"] = np.clip(frame["grade"] + direction * (descriptor["mean_abs_grade"]
                                                          - frame["grade"].abs().mean()), -0.12, 0.12)
    frame["ambient_c"] = descriptor["ambient_c"]
    cold = descriptor["ambient_c"] < 15
    frame["heater_w"] = descriptor["hvac_w"] if cold else 0.0
    frame["ac_w"] = 0.0 if cold else descriptor["hvac_w"]
    return frame


# ---------------------------------------------------------------- falsification
SEARCH_SPACE = {"speed_scale": (0.8, 1.6), "grade_offset": (-0.06, 0.10), "headwind_mps": (-8.0, 18.0),
                "ambient_c": (-25.0, 45.0), "cabin_load_w": (0.0, 6000.0), "extra_mass_kg": (0.0, 400.0),
                "soc_start": (0.10, 1.0)}
HEATING_BELOW_C = 18.0  # the cabin load is a heater below this, air conditioning above
MAX_AC_W = 3500.0


@dataclass
class Requirement:
    name: str
    limit: float
    sense: str  # "max": the measure must stay below the limit; "min": above it
    measure: str  # key of the outcome dictionary
    unit: str = ""

    def margin(self, outcome):
        """Positive means violated, in units of the limit."""
        value = outcome[self.measure]
        gap = value - self.limit if self.sense == "max" else self.limit - value
        return gap / max(abs(self.limit), 1e-6)


def default_requirements(params):
    return [
        Requirement("speed is tracked", 1.0, "max", "tracking_p95_mps", "m/s"),
        Requirement("battery current within limit", params["max_current_a"], "max", "peak_current_a", "A"),
        Requirement("charge reserve at arrival", 0.05, "min", "soc_end", "fraction"),
    ]


def apply_point(x, base_frame, params):
    """A point of the search space (values in SEARCH_SPACE order, or a dict) as a drive."""
    x = dict(x) if isinstance(x, dict) else dict(zip(SEARCH_SPACE, x))
    frame = base_frame.copy()
    frame["speed_mps"] = np.clip(frame["speed_mps"] * x["speed_scale"], 0, 45)
    frame["grade"] = frame["grade"] + x["grade_offset"]
    frame["headwind_mps"] = x["headwind_mps"]
    frame["ambient_c"] = x["ambient_c"]
    heating = x["ambient_c"] < HEATING_BELOW_C
    frame["heater_w"] = x["cabin_load_w"] if heating else 0.0
    frame["ac_w"] = 0.0 if heating else min(x["cabin_load_w"], MAX_AC_W)
    frame["soc"] = x["soc_start"]
    return frame, {**params, "mass_kg": params["mass_kg"] + x["extra_mass_kg"]}


def run_scenario(x, base_frame, simulator, controller, params, substeps=2):
    """Apply a point of the search space to a real drive and run it closed loop.

    Speed tracking, current and consumption count only while the battery holds charge. The
    final state of charge is kept as computed: below zero means the car would not arrive.
    """
    frame, loaded = apply_point(x, base_frame, params)
    full = closed_loop(simulator, controller, frame, loaded, substeps=substeps)
    out = full[full["soc"] > 0]
    distance_km = max(out["speed_mps"].sum() / 1000, 1e-3)
    return {"tracking_p95_mps": float(np.percentile(np.abs(out["speed_mps"] - out["target_speed_mps"]), 95)),
            "peak_current_a": float(out["batt_current_a"].max()),
            "soc_end": float(full["soc"].iloc[-1]),
            "wh_per_km": float(out["batt_power_w"].sum() / 3600 / distance_km)}


def falsify(requirement, base_frame, simulator, controller, params, iterations=8, population=6, seed=0):
    """Maximise the violation margin with differential evolution."""
    history = []

    def objective(x):
        outcome = run_scenario(x, base_frame, simulator, controller, params)
        margin = requirement.margin(outcome)
        history.append(margin)
        return -margin

    solution = differential_evolution(objective, list(SEARCH_SPACE.values()), maxiter=iterations,
                                      popsize=population, seed=seed, polish=False, tol=0.0)
    outcome = run_scenario(solution.x, base_frame, simulator, controller, params)
    return {"requirement": requirement.name, "limit": requirement.limit, "unit": requirement.unit,
            "worst_value": outcome[requirement.measure], "violated": bool(requirement.margin(outcome) > 0),
            "scenario": {k: float(v) for k, v in zip(SEARCH_SPACE, solution.x)},
            "evaluations": len(history), "violating_evaluations": int(np.sum(np.array(history) > 0))}

"""Carry on adjusting the parameters as new logs arrive.

    new logs -> pre-flight gate -> predict each trip before learning from it -> update
             -> promote the new version only if those honest predictions pass the gate
"""
from __future__ import annotations

import numpy as np

from .calibrate import online, registry
from .calibrate.fit import FitResult
from .checks import preflight
from .data import alignment


def state_of(simulator_name, fit, theta, covariance, fixed, capacity, lag_s):
    """Everything a later update needs, as plain JSON types."""
    return {"simulator": simulator_name, "names": list(fit.names),
            "theta": [float(v) for v in theta], "covariance": np.asarray(covariance).tolist(),
            "prior_std": {n: float(fit.prior_std[n]) for n in fit.names},
            "noise_sigma_w": fit.noise_sigma_w, "noise_tau_s": fit.noise_tau_s,
            "trip_bias_w": fit.trip_bias_w, "design_effect": fit.design_effect, "lag_s": float(lag_s),
            "fixed": {k: (np.asarray(v).tolist() if np.ndim(v) else float(v)) for k, v in fixed.items()},
            "capacity_ah": {k: float(v) for k, v in capacity.items()}}


def _resume(state):
    names = state["names"]
    values = dict(zip(names, state["theta"]))
    return FitResult(
        names=names, values=values, std={}, covariance=np.array(state["covariance"]),
        prior_values=values, prior_std=state["prior_std"], noise_sigma_w=state["noise_sigma_w"],
        noise_tau_s=state["noise_tau_s"], samples=0, low={}, high={}, trip_bias_w=state["trip_bias_w"],
        design_effect=state["design_effect"])


def update(pipeline, registry_path, log=print):
    """Update the latest promoted version with the trips in the dataset it has not seen."""
    name = pipeline.vehicle.name
    previous = registry.latest_passed(registry_path, name, pipeline.simulator.name)
    if previous is None:
        raise ValueError(f"no promoted version for {name} / {pipeline.simulator.name} in {registry_path}: "
                         "run the full pipeline first, and note that only parameters which pass the gates "
                         "are promoted")
    trips = pipeline.load_trips()
    if not trips:
        raise ValueError("no usable trips in the new logs")
    used = registry.learned_trips(registry_path, name, previous)
    fresh = [t for t in trips if registry.trip_fingerprint(t) not in used]
    if not fresh:
        raise ValueError("these logs have already been used; learning from them twice would overstate certainty")
    if len(fresh) < len(trips):
        log(f"  skipping {len(trips) - len(fresh)} trips that were already learned from")
    trips = fresh

    checks, _ = preflight.run(pipeline.simulator, None, {"train": trips})
    verdict = preflight.worst(checks)
    for c in checks:
        if c.status != preflight.PASS:
            log(f"  {c.status:4}  {c.name}: {c.detail}")
    if verdict == preflight.FAIL:
        log("  pre-flight failed: nothing was changed")
        return None

    state = previous["state"]
    trips = alignment.with_lag(trips, state["lag_s"])
    start = _resume(state)
    drift = pipeline.config.get("online", {}).get("drift", 0.05)
    table, theta, covariance = online.track(pipeline.simulator, trips, start, drift=drift,
                                            fixed=state["fixed"])
    metrics = {
        "energy_error_median_pct": float(table["energy_error_pct"].abs().median()),
        "without_updating_median_pct": float(table["static_energy_error_pct"].abs().median()),
        "drift_alarms": int((table["bias_z"].abs() > 3).sum()),
    }
    limit = pipeline.config.get("gates", {}).get("energy_error_median_pct", {}).get("max", np.inf)
    passed = metrics["energy_error_median_pct"] <= limit
    new_state = {**state, "theta": [float(v) for v in theta], "covariance": covariance.tolist()}
    entry = registry.register(registry_path, name, trips, new_state, metrics, passed, "update",
                              parent=previous["version"])
    for parameter, before, after in zip(state["names"], state["theta"], theta):
        log(f"  {parameter:24s} {before:10.4g} -> {after:10.4g}")
    log(f"  each trip predicted before learning from it: median energy error "
        f"{metrics['energy_error_median_pct']:.1f}% (without updating "
        f"{metrics['without_updating_median_pct']:.1f}%), {metrics['drift_alarms']} drift alarms")
    log(f"  version {entry['version']} {'promoted' if passed else 'recorded but NOT promoted'}")
    return entry

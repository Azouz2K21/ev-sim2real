"""Bayesian non-linear least squares on the simulator's tunable parameters.

Noise is handled four ways:
  1. residuals beyond 1.345 sigma are down-weighted (Huber), so glitches cannot drag the fit;
  2. 1 Hz residuals are correlated in time, so they are weighted by 1/tau, where tau is the
     integrated autocorrelation time;
  3. a whole trip can be off together (wind, load, tyre pressure), so the uncertainty is
     computed treating each trip, not each sample, as one independent piece of evidence;
  4. each parameter has a Gaussian prior, so a parameter the data cannot identify stays put
     and is reported as such.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from ..data.alignment import Delay, delay

HUBER_C = 1.345
TARGET = "batt_power_w"


@dataclass
class FitResult:
    names: list
    values: dict
    std: dict
    covariance: np.ndarray
    prior_values: dict
    prior_std: dict
    noise_sigma_w: float
    noise_tau_s: float
    samples: int
    low: dict
    high: dict
    trip_bias_w: float = 0.0  # spread of the mean error from one trip to the next
    design_effect: float = 1.0  # how much trip-to-trip errors widen the variance

    def theta(self):
        return np.array([self.values[n] for n in self.names])

    def correlation(self):
        scale = np.sqrt(np.diag(self.covariance))
        return self.covariance / np.outer(scale, scale)

    def identified(self):
        """True where the data shrank the prior uncertainty by more than half."""
        return {n: self.std[n] < 0.5 * self.prior_std[n] for n in self.names}

    def at_bound(self):
        """A parameter pinned to a physical limit means the model is missing something."""
        return {n: min(self.values[n] - self.low[n], self.high[n] - self.values[n])
                < 1e-3 * (self.high[n] - self.low[n]) for n in self.names}

    def summary(self):
        identified, pinned = self.identified(), self.at_bound()
        return [{"parameter": n, "prior": self.prior_values[n], "prior_std": self.prior_std[n],
                 "estimate": self.values[n], "std": self.std[n],
                 "identified": bool(identified[n]), "at_bound": bool(pinned[n])} for n in self.names]


def huber(z, c=HUBER_C):
    """Transform residuals so that ordinary least squares on the result equals the Huber loss."""
    magnitude = np.abs(z)
    return np.where(magnitude <= c, z, np.sign(z) * np.sqrt(np.maximum(2 * c * magnitude - c * c, 0.0)))


def stack(trips, columns):
    return {c: np.concatenate([t.frame[c].to_numpy(float) for t in trips]) for c in columns}


def residuals(simulator, data, names, theta, fixed, shift):
    """Model, delayed the way the log is, minus the log."""
    params = simulator.params({**fixed, **dict(zip(names, theta))})
    return shift(simulator.predict(data, params)[TARGET]) - data[TARGET]


def noise_statistics(simulator, trips, params, max_lag=120):
    """Robust residual spread and integrated autocorrelation time, measured within trips."""
    series = [delay(simulator.predict(t.frame, params)[TARGET], t.meta.get("lag_s", 0.0))
              - t.frame[TARGET].to_numpy(float) for t in trips]
    joined = np.concatenate(series)
    centre = np.median(joined)
    sigma = 1.4826 * np.median(np.abs(joined - centre))
    clipped = [np.clip(s - joined.mean(), -4 * sigma, 4 * sigma) for s in series]
    variance = np.mean(np.concatenate(clipped) ** 2)
    tau = 1.0
    for lag in range(1, max_lag):
        pairs = np.concatenate([s[lag:] * s[:-lag] for s in clipped if len(s) > lag])
        correlation = pairs.mean() / variance
        if correlation <= 0.05:
            break
        tau += 2 * correlation
    return float(max(sigma, 1.0)), float(tau)


def required_columns(simulator):
    return tuple(dict.fromkeys(tuple(simulator.required_inputs) + (TARGET,)))


def clustered_covariance(jacobian, residual, lengths, prior_std):
    """Sandwich estimate  H^-1 (sum_trips g g' + P) H^-1  with H = J'J + P.

    g is one trip's gradient, P the prior precision. Errors may be correlated in any way within
    a trip; only different trips are assumed independent. Never smaller than the naive H^-1.
    """
    data_rows = jacobian[:-len(prior_std)]
    precision = np.diag(1.0 / np.asarray(prior_std) ** 2)
    hessian = data_rows.T @ data_rows + precision
    meat = precision.copy()
    start = 0
    for n in lengths:
        gradient = data_rows[start:start + n].T @ residual[start:start + n]
        meat += np.outer(gradient, gradient)
        start += n
    inverse = np.linalg.inv(hessian)
    robust = inverse @ meat @ inverse
    inflation = np.sqrt(np.maximum(np.diag(robust) / np.diag(inverse), 1.0))
    correlation = robust / np.sqrt(np.outer(np.diag(robust), np.diag(robust)))
    scale = np.sqrt(np.diag(inverse)) * inflation
    return correlation * np.outer(scale, scale)


def fit(simulator, trips, fixed=None):
    """Estimate every tunable parameter of `simulator` from the logged battery power."""
    fixed = dict(fixed or {})
    tunable = simulator.tunable()
    if not tunable:
        raise ValueError(f"simulator {simulator.name!r} declares no tunable parameters")
    names = [p.name for p in tunable]
    prior = np.array([p.value for p in tunable])
    prior_std = np.array([p.prior_std for p in tunable])
    low = np.array([p.low for p in tunable])
    high = np.array([p.high for p in tunable])
    data = stack(trips, required_columns(simulator))
    shift = Delay(trips)
    sigma, tau = noise_statistics(simulator, trips, simulator.params(fixed))

    def objective(theta):
        z = residuals(simulator, data, names, theta, fixed, shift) / sigma
        return np.concatenate([huber(z) / np.sqrt(tau), (theta - prior) / prior_std])

    solution = least_squares(objective, prior, bounds=(low, high), x_scale=prior_std, method="trf")
    covariance = clustered_covariance(solution.jac, solution.fun, [len(t.frame) for t in trips], prior_std)
    std = np.sqrt(np.diag(covariance))
    data_rows = solution.jac[:-len(prior_std)]
    naive = np.diag(np.linalg.inv(data_rows.T @ data_rows + np.diag(1.0 / prior_std ** 2)))
    design_effect = float(max(np.median(std ** 2 / naive), 1.0))
    final = residuals(simulator, data, names, solution.x, fixed, shift)
    trip_means = np.array([part.mean() for part in np.split(final, np.cumsum([len(t.frame) for t in trips])[:-1])])
    return FitResult(
        names=names, values=dict(zip(names, map(float, solution.x))),
        std=dict(zip(names, map(float, std))), covariance=covariance,
        prior_values=dict(zip(names, map(float, prior))),
        prior_std=dict(zip(names, map(float, prior_std))),
        noise_sigma_w=sigma, noise_tau_s=tau, samples=len(data[TARGET]),
        low=dict(zip(names, map(float, low))), high=dict(zip(names, map(float, high))),
        trip_bias_w=float(1.4826 * np.median(np.abs(trip_means - np.median(trip_means)))),
        design_effect=design_effect,
    )

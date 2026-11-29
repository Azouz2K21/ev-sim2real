"""Sensor noise learned from the logs, so simulated telemetry looks like the real thing.

    y[k] = q * round((x[k] + n[k]) / q),   n[k] = phi * n[k-1] + w[k],   w ~ N(0, s_w^2)

q is the quantisation step of the logger, n is first-order autoregressive noise, and a share
of samples is dropped. sigma and phi are measured while the car stands still, when the true
signal is constant and everything that moves is noise.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy.signal import lfilter


@dataclass
class SensorNoise:
    sigma: float  # standard deviation of the correlated noise
    phi: float  # lag-one autocorrelation
    step: float  # quantisation step
    dropout: float  # share of samples missing

    def apply(self, clean, rng):
        clean = np.asarray(clean, float)
        innovation = rng.normal(0.0, self.sigma * np.sqrt(max(1.0 - self.phi ** 2, 0.0)), len(clean))
        noise = np.empty(len(clean))
        state = rng.normal(0.0, self.sigma)
        for i, w in enumerate(innovation):
            state = self.phi * state + w
            noise[i] = state
        noisy = clean + noise
        if self.step > 0:
            noisy = np.round(noisy / self.step) * self.step
        noisy[rng.random(len(noisy)) < self.dropout] = np.nan
        return noisy

    def as_dict(self):
        return asdict(self)


def quantisation_step(values):
    """The most common gap between distinct logged values."""
    distinct = np.unique(np.asarray(values, float)[np.isfinite(values)])
    gaps = np.round(np.diff(distinct), 6)
    gaps = gaps[gaps > 0]
    if len(gaps) == 0:
        return 0.0
    found, counts = np.unique(gaps, return_counts=True)
    return float(found[np.argmax(counts)])


def standstill_segments(time_s, speed, values, minimum=8):
    """Runs of consecutive samples with the vehicle stopped."""
    stopped = np.asarray(speed) <= 0.05
    edges = np.flatnonzero(np.diff(np.concatenate([[0], stopped.astype(int), [0]])))
    return [np.asarray(values, float)[a:b] for a, b in zip(edges[::2], edges[1::2]) if b - a >= minimum]


def describe(segments, step=0.0):
    """Spread and lag-one autocorrelation around each segment's own level. Jumps larger than
    four robust standard deviations are load switching, not sensor noise, and are excluded."""
    centred = [np.asarray(s, float) - np.median(s) for s in segments]
    pooled = np.concatenate(centred)
    limit = 4 * max(1.4826 * np.median(np.abs(pooled)), step, 1e-9)
    kept = np.abs(pooled) <= limit
    pairs = np.concatenate([c[1:] * c[:-1] * ((np.abs(c[1:]) <= limit) & (np.abs(c[:-1]) <= limit))
                            for c in centred])
    variance = float(np.mean(pooled[kept] ** 2))
    return {"std": float(np.sqrt(variance)),
            "lag1": float(np.mean(pairs) / variance) if variance else 0.0}


def estimate(segments, step, dropout, seed=0):
    """Choose sigma and phi so that *quantised* synthetic noise has the measured spread and
    autocorrelation (method of simulated moments; quantisation makes a formula unreliable)."""
    rng = np.random.default_rng(seed)
    if len(segments) > 400:  # a random subset is enough and keeps the search fast
        segments = [segments[i] for i in rng.choice(len(segments), 400, replace=False)]
    target = describe(segments, step)
    if target["std"] == 0:
        return SensorNoise(0.0, 0.0, step, dropout)
    lengths = [len(s) for s in segments]
    edges = np.cumsum(lengths)[:-1]
    white = rng.standard_normal(sum(lengths))  # same random numbers for every candidate
    offsets = np.repeat(rng.uniform(0.0, step or 1.0, len(lengths)), lengths)
    best = (np.inf, 0.0, 0.0)
    for phi in np.linspace(0.0, 0.98, 25):
        unit = lfilter([np.sqrt(1.0 - phi ** 2)], [1.0, -phi], white)
        for sigma in target["std"] * np.linspace(0.1, 1.6, 31):
            values = offsets + sigma * unit
            if step > 0:
                values = np.round(values / step) * step
            got = describe(np.split(values, edges), step)
            miss = (got["std"] / target["std"] - 1) ** 2 + (got["lag1"] - target["lag1"]) ** 2
            if miss < best[0]:
                best = (miss, float(sigma), float(phi))
    return SensorNoise(best[1], best[2], step, dropout)


def fit_eved(raw: pd.DataFrame, channels=None):
    """Noise models for the electrical channels of the raw (native-rate) eVED table."""
    channels = channels or {"batt_current_a": "HV Battery Current[A]",
                            "batt_voltage_v": "HV Battery Voltage[V]"}
    raw = raw.sort_values(["VehId", "Trip", "Timestamp(ms)"])
    groups = list(raw.groupby(["VehId", "Trip"], sort=False))
    seen = total = 0
    for _, g in groups:
        seconds = np.unique((g["Timestamp(ms)"].to_numpy() // 1000).astype(np.int64))
        seen += len(seconds)
        total += int(seconds[-1] - seconds[0]) + 1
    dropout = 1.0 - seen / total
    models, samples = {}, {}
    for name, column in channels.items():
        segments = []
        for _, g in groups:
            segments += standstill_segments(g["Timestamp(ms)"], g["Vehicle Speed[km/h]"], g[column])
        step = quantisation_step(raw[column].to_numpy())
        models[name] = estimate(segments, step, dropout)
        samples[name] = segments
    return models, samples

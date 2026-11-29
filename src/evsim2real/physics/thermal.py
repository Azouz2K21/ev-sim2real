"""Lumped thermal nodes driven by heat loss and cooled by the measured coolant.

Each node obeys   dT/dt = gain * Q - (T - T_coolant) / tau
where Q is the heat produced in the part (W), gain is 1 / heat capacity times the share of Q
that lands in the node (K/J), and tau = thermal resistance times capacity (s). Written this way
both unknowns are identifiable from temperature logs.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares


def simulate_node(heat_w, coolant_c, t0, gain, tau, dt=1.0):
    """Exact discretisation of the first-order node with inputs held over each step."""
    heat_w = np.asarray(heat_w, float)
    coolant_c = np.asarray(coolant_c, float)
    decay = np.exp(-dt / tau)
    out = np.empty_like(heat_w)
    temperature = float(t0)
    for i in range(len(heat_w)):
        out[i] = temperature
        target = coolant_c[i] + gain * heat_w[i] * tau
        temperature = target + (temperature - target) * decay
    return out


def fit_node(segments, x0=(2e-5, 600.0), bounds=((1e-7, 20.0), (1e-2, 2e4))):
    """Fit (gain, tau) over many trips. A segment is (heat_w, coolant_c, measured_c).

    Each trip is simulated forward from its first measurement only: there is no feedback of
    later measurements, so the error is a genuine prediction error.
    """
    def residuals(log_theta):
        gain, tau = np.exp(log_theta)
        return np.concatenate([
            simulate_node(q, c, measured[0], gain, tau) - measured for q, c, measured in segments
        ])

    solution = least_squares(residuals, np.log(x0), bounds=(np.log(bounds[0]), np.log(bounds[1])),
                             loss="soft_l1", f_scale=3.0)
    gain, tau = np.exp(solution.x)
    pinned = {name: bool(min(value / low, high / value) < 1.01)
              for name, value, low, high in (("gain", gain, bounds[0][0], bounds[1][0]),
                                             ("tau", tau, bounds[0][1], bounds[1][1]))}
    return {"gain_k_per_j": float(gain), "tau_s": float(tau), "gain_at_bound": pinned["gain"],
            "tau_at_bound": pinned["tau"]}

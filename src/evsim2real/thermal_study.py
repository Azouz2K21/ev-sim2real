"""Calibrate the thermal nodes against measured stator, rotor and battery temperatures.

Heat is not logged, so it is computed by the physics model from the logged speed (road grade
assumed flat) and the measured auxiliary power. Each trip is then simulated forward from its
first temperature reading only and compared with the rest of the trip.
"""
from __future__ import annotations

import numpy as np

from .data.trips import chronological_split
from .physics import thermal

NODES = {
    "stator": ("motor_temp_c", "motor_coolant_c", "motor"),
    "rotor": ("rotor_temp_c", "motor_coolant_c", "motor"),
    "battery": ("batt_temp_c", "batt_coolant_c", "battery"),
}


def heat_sources(simulator, frame, params):
    """Heat in watts produced in the motor and in the battery, estimated from the drive."""
    predicted = simulator.predict(frame, params)
    motor = predicted["motor_loss_w"]
    terminal = predicted["batt_power_w"] + frame["aux_w"].to_numpy(float)
    current = terminal / np.maximum(frame["batt_voltage_v"].to_numpy(float), 250.0)
    return {"motor": motor, "battery": current ** 2 * params["battery_resistance_ohm"]}


def run(simulator, trips, log=print):
    split = chronological_split(trips, (0.70, 0.0, 0.30))
    params = simulator.params()
    heat = {t.trip_id: heat_sources(simulator, t.frame, params) for t in split["train"] + split["test"]}
    results, series = {}, {}
    for node, (measured, coolant, source) in NODES.items():
        segments = [(heat[t.trip_id][source], t.frame[coolant].to_numpy(float),
                     t.frame[measured].to_numpy(float)) for t in split["train"]]
        fitted = thermal.fit_node(segments)
        errors = {"model": [], "hold first value": [], "equal to coolant": []}
        traces = {}
        for t in split["test"]:
            truth = t.frame[measured].to_numpy(float)
            cool = t.frame[coolant].to_numpy(float)
            model = thermal.simulate_node(heat[t.trip_id][source], cool, truth[0],
                                          fitted["gain_k_per_j"], fitted["tau_s"])
            errors["model"].append(model - truth)
            errors["hold first value"].append(truth[0] - truth)
            errors["equal to coolant"].append(cool - truth)
            traces[t.trip_id] = (truth, model, cool, heat[t.trip_id][source])
        rmse = {k: float(np.sqrt(np.mean(np.concatenate(v) ** 2))) for k, v in errors.items()}
        peaks = np.array([traces[k][1].max() - traces[k][0].max() for k in traces])
        span = float(np.median([traces[k][0].max() - traces[k][0].min() for k in traces]))
        results[node] = {**fitted, "rmse_c": rmse, "peak_error_mae_c": float(np.mean(np.abs(peaks))),
                         "median_temperature_span_c": span,
                         "beats_baselines": rmse["model"] < min(rmse["hold first value"],
                                                                rmse["equal to coolant"])}
        series[node] = traces
        log(f"  {node}: test RMSE {rmse['model']:.2f} C (hold {rmse['hold first value']:.2f}, "
            f"coolant {rmse['equal to coolant']:.2f}), tau {fitted['tau_s']:.0f} s"
            + (f"  AT LIMIT: not identified, temperature moves only {span:.1f} C per trip"
               if fitted["tau_at_bound"] else ""))
    return {"train_trips": len(split["train"]), "test_trips": len(split["test"]), "nodes": results}, series

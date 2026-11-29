"""Compare predictions with logged telemetry, trip by trip, and apply acceptance gates."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..calibrate.fit import TARGET
from ..physics import battery

ENERGY_FLOOR_WH = 200.0  # avoids percentage errors exploding on trips with near-zero net energy


def evaluate(trips, predict_power, params_for):
    """`predict_power(trip)` gives watts; `params_for(trip)` gives the battery parameters.

    State of charge and voltage are simulated from the predicted power, starting at the first
    logged state of charge, so their errors accumulate just as they would in use.
    """
    rows, series = [], {}
    for trip in trips:
        frame = trip.frame
        power = np.asarray(predict_power(trip), float)
        logged = frame[TARGET].to_numpy(float)
        params = params_for(trip)
        energy, truth = power.sum() / 3600.0, logged.sum() / 3600.0
        row = {"trip_id": trip.trip_id, "vehicle_id": trip.vehicle_id, "km": trip.distance_m / 1000,
               "ambient_c": float(frame["ambient_c"].mean()), "energy_wh": truth, "energy_sim_wh": energy,
               "energy_error_pct": 100.0 * (energy - truth) / max(abs(truth), ENERGY_FLOOR_WH),
               "power_rmse_w": float(np.sqrt(np.mean((power - logged) ** 2))),
               "power_mae_w": float(np.mean(np.abs(power - logged)))}
        extra = {"batt_power_w": power}
        if "soc" in frame:
            soc, current = battery.integrate_soc(power, frame["soc"].iloc[0], 1.0, params)
            voltage = battery.ocv(soc, params) - current * params["battery_resistance_ohm"]
            row["soc_end_error_pts"] = 100.0 * float(soc[-1] - frame["soc"].iloc[-1])
            row["voltage_rmse_v"] = float(np.sqrt(np.mean((voltage - frame["batt_voltage_v"]) ** 2)))
            extra.update(soc=soc, batt_current_a=current, batt_voltage_v=voltage)
        rows.append(row)
        series[trip.trip_id] = extra
    table = pd.DataFrame(rows)
    logged = np.concatenate([t.frame[TARGET].to_numpy(float) for t in trips])
    predicted = np.concatenate([series[t.trip_id]["batt_power_w"] for t in trips])
    residual = predicted - logged
    summary = {
        "trips": len(table),
        "km": float(table["km"].sum()),
        "power_rmse_kw": float(np.sqrt(np.mean(residual ** 2)) / 1000),
        "power_mae_kw": float(np.mean(np.abs(residual)) / 1000),
        "power_r2": float(1 - np.mean(residual ** 2) / np.var(logged)),
        "energy_error_median_pct": float(table["energy_error_pct"].abs().median()),
        "energy_error_mean_pct": float(table["energy_error_pct"].abs().mean()),
        "energy_bias_pct": float(table["energy_error_pct"].mean()),
        "total_energy_error_pct": float(100 * (table["energy_sim_wh"].sum() / table["energy_wh"].sum() - 1)),
    }
    if "soc_end_error_pts" in table:
        summary["soc_end_mae_pts"] = float(table["soc_end_error_pts"].abs().mean())
        summary["voltage_rmse_v"] = float(np.sqrt(np.mean(table["voltage_rmse_v"] ** 2)))
    return summary, table, series


def apply_gates(summary, gates):
    """Each gate is {metric: {max: x}} or {metric: {min: x}}."""
    results = []
    for metric, rule in gates.items():
        if metric not in summary:
            results.append({"metric": metric, "value": None, "limit": str(rule), "passed": False})
            continue
        value = summary[metric]
        passed = value <= rule["max"] if "max" in rule else value >= rule["min"]
        limit = f"<= {rule['max']}" if "max" in rule else f">= {rule['min']}"
        results.append({"metric": metric, "value": float(value), "limit": limit, "passed": bool(passed)})
    return results

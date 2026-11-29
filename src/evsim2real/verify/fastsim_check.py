"""Independent cross-check against FASTSim (US National Laboratory of the Rockies, Apache-2.0).

FASTSim drives its own published 24 kWh Nissan Leaf over the same speed and grade traces, with
the logged heater and A/C added to its auxiliary load. It is not tuned to these logs, so it
shows how hard the problem is for a reference simulator. Optional: pip install fastsim.
"""
from __future__ import annotations

import logging

import numpy as np

FASTSIM_LEAF_ID = 19  # "2016 Leaf 24 kWh" in FASTSim's vehicle database


def available():
    try:
        import fastsim  # noqa: F401
    except ImportError:
        return False
    return True


def predict_all(trips):
    """Battery power in watts for each trip, as computed by FASTSim."""
    from fastsim import cycle, simdrive, vehicle
    # its per-trip energy-audit notices would drown the pipeline log
    for name, log in logging.Logger.manager.loggerDict.items():
        if name.startswith("fastsim") and isinstance(log, logging.Logger):
            log.setLevel(logging.ERROR)
    leaf = vehicle.Vehicle.from_vehdb(FASTSIM_LEAF_ID)
    out = {}
    for trip in trips:
        f = trip.frame
        drive_cycle = cycle.Cycle.from_dict({
            "name": trip.trip_id, "time_s": f["time_s"].to_numpy(float),
            "mps": f["speed_mps"].to_numpy(float), "grade": f["grade"].to_numpy(float),
            "road_type": np.zeros(len(f))})
        sim = simdrive.SimDrive(drive_cycle, leaf)
        soc = float(np.clip(f["soc"].iloc[0], leaf.min_soc + 0.001, leaf.max_soc - 0.001))
        sim.sim_drive(init_soc=soc,
                      aux_in_kw_override=leaf.aux_kw + (f["heater_w"] + f["ac_w"]).to_numpy(float) / 1000.0)
        out[trip.trip_id] = np.asarray(sim.ess_kw_out_ach, float) * 1000.0
    return out

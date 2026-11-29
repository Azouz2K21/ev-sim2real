"""Turn each log format into canonical 1 Hz trips. Add a dataset by adding a function here,
or use `load_csv` with a mapping file and no code at all."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from ..signals import SIGNALS, convert
from .trips import Trip, add_acceleration, grade_from_elevation, to_one_hz, usable


def load_eved_leaf(data_dir="data"):
    """2013 Nissan Leaf trips from eVED. The source logs discharge as negative current."""
    raw = pd.read_parquet(Path(data_dir) / "leaf_raw.parquet")
    raw = raw.sort_values(["VehId", "Trip", "Timestamp(ms)"]).drop_duplicates(["VehId", "Trip", "Timestamp(ms)"])
    trips = []
    for (vehicle, trip), group in raw.groupby(["VehId", "Trip"], sort=True):
        current = -group["HV Battery Current[A]"].to_numpy(float)
        voltage = group["HV Battery Voltage[V]"].to_numpy(float)
        segments = to_one_hz(group["Timestamp(ms)"].to_numpy(float) / 1000.0, {
            "speed_mps": convert(group["Vehicle Speed[km/h]"].to_numpy(float), "km/h", "m/s"),
            "elevation_m": group["Elevation Smoothed[m]"].to_numpy(float),
            "ambient_c": group["OAT[DegC]"].to_numpy(float),
            "batt_current_a": current,
            "batt_voltage_v": voltage,
            "batt_power_w": current * voltage,
            "soc": convert(group["HV Battery SOC[%]"].to_numpy(float), "%", "fraction"),
            "heater_w": group["Heater Power[Watts]"].to_numpy(float),
            "ac_w": group["Air Conditioning Power[Watts]"].to_numpy(float),
        })
        start = float(group["DayNum"].iloc[0])
        for part, frame in enumerate(segments):
            if frame.isna().any().any():
                continue
            add_acceleration(frame)
            frame["grade"] = grade_from_elevation(frame["elevation_m"], frame["speed_mps"])
            frame["headwind_mps"] = 0.0
            item = Trip(f"{int(vehicle)}-{int(trip)}-{part}", str(int(vehicle)), start, frame,
                        {"dataset": "eVED", "assumed": ["headwind_mps"]})
            if usable(item):
                trips.append(item)
    return trips


# value_id -> canonical signal, from the dataset's value_overview.csv
_TUM_IDS = {4: "speed_mps", 15: "ambient_c", 56: "aux_w", 900: "soc", 961: "motor_temp_c",
            1265: "rotor_temp_c", 1269: "motor_coolant_c", 1272: "batt_coolant_c",
            1209: "batt_temp_c", 1200: "batt_voltage_v"}


def load_tum(data_dir="data", min_duration_s=600):
    """CUPRA Born / VW ID.3 trips. No position is published, so road grade is assumed flat."""
    trips = []
    for path in sorted((Path(data_dir) / "tum").glob("*.parquet")):
        raw = pd.read_parquet(path)
        raw = raw[raw["value_id"].isin(_TUM_IDS)].sort_values("time")
        if raw.empty:
            continue
        origin = raw["time"].iloc[0].normalize()
        seconds = (raw["time"] - origin).dt.total_seconds().to_numpy()
        speed_times = seconds[raw["value_id"].to_numpy() == 4]
        breaks = np.flatnonzero(np.diff(speed_times) > 60) + 1
        for number, block in enumerate(np.split(speed_times, breaks)):
            if len(block) < 2 or block[-1] - block[0] < min_duration_s:
                continue
            lo, hi = np.searchsorted(seconds, [block[0] - 15, block[-1] + 15])
            part, t = raw.iloc[lo:hi], seconds[lo:hi]
            grid = np.arange(np.ceil(block[0]), np.floor(block[-1]))
            columns, complete = {"time_s": grid - grid[0]}, True
            for value_id, name in _TUM_IDS.items():
                mask = part["value_id"].to_numpy() == value_id
                if mask.sum() < 2:
                    complete = False
                    break
                values = part["value"].to_numpy(float)[mask]
                spec = SIGNALS.get(name)
                if name == "speed_mps":
                    valid = (values >= 0) & (values <= 250)  # still km/h here
                elif name == "soc":
                    valid = (values >= 0) & (values <= 100)
                else:  # sensor dropouts appear as values such as 1023.8 C
                    valid = (values >= spec.low) & (values <= spec.high)
                if valid.sum() < 2:
                    complete = False
                    break
                series = pd.Series(values[valid]).groupby(np.floor(t[mask][valid])).mean()
                columns[name] = np.interp(grid, series.index.to_numpy(), series.to_numpy())
            if not complete:
                continue
            frame = pd.DataFrame(columns)
            frame["speed_mps"] = convert(frame["speed_mps"], "km/h", "m/s")
            frame["soc"] = convert(frame["soc"], "%", "fraction")
            frame["grade"] = 0.0
            frame["elevation_m"] = 300.0
            frame["headwind_mps"] = 0.0
            frame["heater_w"] = 0.0  # cabin heating is already inside the measured auxiliary power
            frame["ac_w"] = 0.0
            add_acceleration(frame)
            day = (origin - pd.Timestamp("2021-01-01")).days + block[0] / 86400.0
            item = Trip(f"{path.stem}-{number}", path.stem, float(day), frame,
                        {"dataset": "TUM-UDS", "assumed": ["grade", "elevation_m", "headwind_mps"]})
            if usable(item, min_duration_s=min_duration_s):
                trips.append(item)
    return trips


def load_csv(csv_path, mapping_path, vehicle_id="custom"):
    """Bring your own log. The mapping file says which column is which signal, and its unit:

        time: {column: t, unit: s}
        signals:
          speed_mps:      {column: VehSpd, unit: km/h}
          batt_current_a: {column: PackI,  unit: A, scale: -1}
        trip_column: TripNo        # optional
        start_column: StartedAt    # optional: date or number giving when each trip began

    Trips are put in time order, because later trips are what the pipeline is tested on. Order
    comes from `start_column` if named, otherwise from the first value of the time column; trips
    whose clocks all start alike keep the order of the file.
    """
    mapping = yaml.safe_load(Path(mapping_path).read_text(encoding="utf-8"))
    table = pd.read_csv(csv_path)
    unknown = set(mapping["signals"]) - set(SIGNALS)
    if unknown:
        raise ValueError(f"mapping names signals that do not exist: {sorted(unknown)}")
    trip_column, start_column = mapping.get("trip_column"), mapping.get("start_column")
    groups = list(table.groupby(trip_column, sort=False)) if trip_column else [("all", table)]

    def began(group):
        if not start_column:
            return float(group[mapping["time"]["column"]].iloc[0])
        value = group[start_column].iloc[0]
        return float(value) if np.isreal(value) else pd.Timestamp(value).timestamp()

    groups.sort(key=lambda item: began(item[1]))  # stable: ties keep file order
    trips = []
    for key, group in groups:
        time_spec = mapping["time"]
        time_s = convert(group[time_spec["column"]].to_numpy(float), time_spec.get("unit", "s"), "s")
        columns = {}
        for name, spec in mapping["signals"].items():
            values = group[spec["column"]].to_numpy(float) * spec.get("scale", 1.0)
            columns[name] = convert(values, spec.get("unit", SIGNALS[name].unit), SIGNALS[name].unit)
        if "batt_power_w" not in columns and {"batt_current_a", "batt_voltage_v"} <= set(columns):
            columns["batt_power_w"] = columns["batt_current_a"] * columns["batt_voltage_v"]
        for part, frame in enumerate(to_one_hz(time_s, columns)):
            assumed = []
            if "elevation_m" in frame and "grade" not in frame:
                frame["grade"] = grade_from_elevation(frame["elevation_m"], frame["speed_mps"])
            for name, default in (("grade", 0.0), ("elevation_m", 0.0), ("headwind_mps", 0.0),
                                  ("ambient_c", 20.0), ("heater_w", 0.0), ("ac_w", 0.0)):
                if name not in frame:
                    frame[name] = default
                    assumed.append(name)
            add_acceleration(frame)
            trips.append(Trip(f"{key}-{part}", str(vehicle_id), float(len(trips)), frame,
                              {"dataset": Path(csv_path).name, "assumed": assumed}))
    return trips

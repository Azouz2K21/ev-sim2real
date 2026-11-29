"""The trip container, shared cleaning steps and the time-ordered train/validation/test split."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..signals import SIGNALS


@dataclass
class Trip:
    trip_id: str
    vehicle_id: str
    start_day: float  # days since the dataset's reference date, used only for ordering
    frame: pd.DataFrame  # canonical signals at a fixed 1 Hz
    meta: dict = field(default_factory=dict)

    @property
    def duration_s(self):
        return float(len(self.frame))

    @property
    def distance_m(self):
        return float(self.frame["speed_mps"].sum())


def to_one_hz(time_s, columns: dict, max_gap_s=10):
    """Average raw samples into 1 s bins and split wherever the log has a long gap.

    `columns` maps signal name to raw array. Averaging (rather than picking a sample) keeps the
    energy of a power signal. Returns a list of frames, one per uninterrupted segment.
    """
    raw = pd.DataFrame(columns)
    raw["second"] = np.floor(np.asarray(time_s, float)).astype(np.int64)
    binned = raw.groupby("second").mean()
    seconds = binned.index.to_numpy()
    breaks = np.flatnonzero(np.diff(seconds) > max_gap_s) + 1
    segments = []
    for part in np.split(np.arange(len(seconds)), breaks):
        if len(part) < 2:
            continue
        piece = binned.iloc[part]
        grid = np.arange(piece.index[0], piece.index[-1] + 1)
        piece = piece.reindex(grid).interpolate(limit_direction="both")
        piece.insert(0, "time_s", (grid - grid[0]).astype(float))
        segments.append(piece.reset_index(drop=True))
    return segments


def add_acceleration(frame):
    speed = frame["speed_mps"].rolling(3, center=True, min_periods=1).mean().to_numpy()
    frame["accel_mps2"] = np.gradient(speed) if len(speed) > 1 else 0.0
    return frame


def grade_from_elevation(elevation_m, speed_mps, half_window_s=7, limit=0.12, min_distance_m=20.0):
    """Slope as elevation change over distance travelled in a centred window (1 Hz input)."""
    elevation = pd.Series(np.asarray(elevation_m, float)).rolling(15, center=True, min_periods=1).mean().to_numpy()
    distance = np.cumsum(np.asarray(speed_mps, float))
    n = len(elevation)
    ahead = np.minimum(np.arange(n) + half_window_s, n - 1)
    behind = np.maximum(np.arange(n) - half_window_s, 0)
    run = distance[ahead] - distance[behind]
    rise = elevation[ahead] - elevation[behind]
    grade = np.where(run >= min_distance_m, rise / np.maximum(run, min_distance_m), 0.0)
    return np.clip(grade, -limit, limit)


def usable(trip, min_duration_s=300, min_distance_m=2000.0):
    return trip.duration_s >= min_duration_s and trip.distance_m >= min_distance_m


def chronological_split(trips, fractions=(0.70, 0.15, 0.15)):
    """Split each vehicle's trips by time, so the test set is always later than the training set."""
    split = {"train": [], "val": [], "test": []}
    for vehicle in sorted({t.vehicle_id for t in trips}):
        own = sorted((t for t in trips if t.vehicle_id == vehicle), key=lambda t: (t.start_day, t.trip_id))
        a = int(round(len(own) * fractions[0]))
        b = int(round(len(own) * (fractions[0] + fractions[1])))
        split["train"] += own[:a]
        split["val"] += own[a:b]
        split["test"] += own[b:]
    for part in split.values():
        part.sort(key=lambda t: (t.start_day, t.trip_id))
    return split


def signal_columns(frame):
    return [c for c in frame.columns if c in SIGNALS]

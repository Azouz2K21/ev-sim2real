"""A small append-only record of every parameter set the pipeline has produced.

Each entry holds everything needed to carry on adapting from it, and whether it passed its
gates. A version that failed is kept for the record but is never built upon.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


def trip_fingerprint(trip):
    """Identifies a drive by what was logged, so renaming or re-exporting it changes nothing."""
    digest = hashlib.sha256(f"{trip.vehicle_id}/{len(trip.frame)}/".encode())
    if "batt_power_w" in trip.frame:
        digest.update(np.round(trip.frame["batt_power_w"].to_numpy(float) / 10.0).astype(np.int64).tobytes())
    return digest.hexdigest()[:16]


def learned_trips(path, vehicle_name, entry):
    """Every drive that went into `entry`, following its chain of parent versions."""
    versions = {e["version"]: e for e in history(path, vehicle_name)}
    seen = set()
    while entry is not None:
        seen.update(entry["trip_fingerprints"])
        entry = versions.get(entry["parent"])
    return seen


def history(path, vehicle_name=None):
    path = Path(path)
    if not path.exists():
        return []
    entries = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [e for e in entries if vehicle_name in (None, e["vehicle"])]


def latest_passed(path, vehicle_name, simulator_name):
    found = [e for e in history(path, vehicle_name)
             if e["passed"] and e["state"]["simulator"] == simulator_name]
    return found[-1] if found else None


def register(path, vehicle_name, trips, state, metrics, passed, source, parent=None):
    """Append a new version and return it. Earlier versions are never rewritten."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "version": len(history(path, vehicle_name)) + 1,
        "parent": parent,
        "vehicle": vehicle_name,
        "source": source,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "trip_fingerprints": [trip_fingerprint(t) for t in trips],
        "trips": len(trips),
        "passed": bool(passed),
        "metrics": metrics,
        "parameters": dict(zip(state["names"], state["theta"])),
        "state": state,
    }
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, default=float) + "\n")
    return entry

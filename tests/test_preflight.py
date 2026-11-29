"""The gate must stop the mistakes that silently ruin a calibration."""
from evsim2real.checks import preflight
from evsim2real.controller import Controller, DriverController
from evsim2real.data.trips import Trip, add_acceleration, chronological_split


def changed(trips, edit, vehicle_id=None):
    out = []
    for trip in trips:
        frame = edit(trip.frame.copy())
        out.append(Trip(trip.trip_id, vehicle_id or trip.vehicle_id, trip.start_day, frame, dict(trip.meta)))
    return out


def verdict(simulator, trips, controller=None):
    controller = controller or DriverController(simulator)
    checks, _ = preflight.run(simulator, controller, chronological_split(trips))
    return preflight.worst(checks), [c.name for c in checks if c.status == preflight.FAIL]


def test_matching_data_is_allowed(simulator, trips):
    status, failed = verdict(simulator, trips)
    assert status != preflight.FAIL, failed


def test_missing_signal(simulator, trips):
    status, failed = verdict(simulator, changed(trips, lambda f: f.drop(columns="grade")))
    assert status == preflight.FAIL and "simulator inputs present in logs" in failed


def test_speed_in_the_wrong_unit(simulator, trips):
    def to_kmh(frame):
        frame["speed_mps"] *= 3.6
        return add_acceleration(frame)

    status, failed = verdict(simulator, changed(trips, to_kmh))
    assert status == preflight.FAIL and "speed unit sanity" in failed


def test_other_vehicle(simulator, trips):
    status, failed = verdict(simulator, changed(trips, lambda f: f, vehicle_id="999"))
    assert status == preflight.FAIL and "log vehicles match the profile" in failed


def test_flipped_current_sign(simulator, trips):
    def flip(frame):
        frame["batt_current_a"] *= -1
        frame["batt_power_w"] *= -1
        return frame

    status, failed = verdict(simulator, changed(trips, flip))
    assert status == preflight.FAIL and "current sign convention (discharge positive)" in failed


def test_controller_needing_an_unavailable_signal(simulator, trips):
    class Lidar(Controller):
        requires = ("speed_mps", "lead_vehicle_gap_m")

    status, failed = verdict(simulator, trips, Lidar())
    assert status == preflight.FAIL and "controller observations available" in failed

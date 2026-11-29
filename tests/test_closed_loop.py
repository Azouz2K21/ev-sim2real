import numpy as np

from evsim2real.controller import Controller, DriverController, closed_loop
from evsim2real.data.trips import Trip
from evsim2real.ml.residual import ResidualModel
from evsim2real.ml import scenarios
from evsim2real.plugins import load_class
from evsim2real.simulator import Simulator

from conftest import ROOT


def test_driver_tracks_the_logged_speed(simulator, trips):
    out = closed_loop(simulator, DriverController(simulator), trips[0].frame, simulator.params())
    assert np.sqrt(np.mean((out["speed_mps"] - out["target_speed_mps"]) ** 2)) < 0.3


def test_current_protection_reduces_peak_current(simulator, trips):
    frame = trips[0].frame.copy()
    frame["grade"] = 0.09
    frame["heater_w"] = 5000.0
    params = simulator.params()
    plain = closed_loop(simulator, DriverController(simulator), frame, params)
    limit = 0.7 * plain["batt_current_a"].max()
    held = closed_loop(simulator, DriverController(simulator, current_limit_a=limit), frame, params)
    assert held["batt_current_a"].max() < 1.05 * limit < plain["batt_current_a"].max()


def test_rare_scenarios_are_rare_and_physical(trips):
    rare, drives, info = scenarios.rare_scenarios(trips, count=6)
    assert len(rare) == len(drives) > 0
    # judged on the drive that was built, not on what was asked for
    for drive, row, density in zip(drives, rare.to_dict("records"), info["log_density"]):
        assert density < info["log_density_threshold"]
        for name, value in scenarios.describe_frame(drive).items():
            assert np.isclose(value, row[name]), name
    for name, (low, high) in scenarios.PHYSICAL.items():
        assert rare[name].between(low, high).all(), name


def test_nothing_is_measured_on_an_empty_battery(simulator, trips):
    point = {"speed_scale": 1.6, "grade_offset": 0.09, "headwind_mps": 15.0, "ambient_c": 35.0,
             "cabin_load_w": 6000.0, "extra_mass_kg": 400.0, "soc_start": 0.10}
    params = simulator.params()
    frame, loaded = scenarios.apply_point(point, trips[0].frame, params)
    assert frame["heater_w"].max() == 0 and frame["ac_w"].max() == scenarios.MAX_AC_W
    full = closed_loop(simulator, DriverController(simulator), frame, loaded, substeps=2)
    assert full["soc"].min() < 0
    outcome = scenarios.run_scenario(point, trips[0].frame, simulator, DriverController(simulator), params)
    assert outcome["peak_current_a"] == full.loc[full["soc"] > 0, "batt_current_a"].max()
    assert outcome["soc_end"] < 0


def test_unhelpful_correction_is_not_applied(simulator, trips):
    params = simulator.params()
    perfect = []
    for trip in trips[20:24]:  # validation trips that physics already explains exactly
        frame = trip.frame.copy()
        frame["batt_power_w"] = simulator.predict(frame, params)["batt_power_w"]
        perfect.append(Trip(trip.trip_id, trip.vehicle_id, trip.start_day, frame, {}))
    model = ResidualModel(simulator, params).fit(trips[:20], perfect, max_iterations=40)
    assert not model.report["improves_validation"]
    assert np.all(model.predict(trips[0].frame)[1] == 0)


def test_example_plugins_load_and_run(vehicle, trips):
    simulator = load_class(f"{ROOT / 'examples' / 'my_simulator.py'}:ConstantEfficiency", Simulator)(vehicle)
    controller = load_class(f"{ROOT / 'examples' / 'my_controller.py'}:SpeedPI", Controller)()
    out = simulator.predict(trips[0].frame, simulator.params({"eta_drive": 0.9}))
    assert np.all(np.isfinite(out["batt_power_w"]))
    assert -1.0 <= controller.act({"speed_mps": 0.0, "target_speed_mps": 30.0}, 0.2) <= 1.0

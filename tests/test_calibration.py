import numpy as np
import pytest

from evsim2real.calibrate import fit, online
from evsim2real.data import alignment, synthetic

FIXED = {"capacity_ah": synthetic.TRUTH["capacity_ah"],
         "battery_resistance_ohm": synthetic.TRUTH["battery_resistance_ohm"]}
CHECKED = ("cda_m2", "crr", "loss_copper_w_per_nm2", "regen_fraction", "hvac_scale")


@pytest.fixture(scope="module")
def aligned(simulator, trips):
    return alignment.with_lag(trips, alignment.estimate_lag(simulator, trips)["lag_s"])


@pytest.fixture(scope="module")
def result(simulator, aligned):
    return fit.fit(simulator, aligned, fixed=FIXED)


def test_lag_is_found(simulator, trips):
    assert alignment.estimate_lag(simulator, trips)["lag_s"] == pytest.approx(0.6, abs=0.1)


def test_known_parameters_are_recovered(result):
    for name in CHECKED:
        assert abs(result.values[name] - synthetic.TRUTH[name]) < 4 * result.std[name], name


def test_ignoring_the_delay_biases_the_fit(simulator, trips, result):
    naive = fit.fit(simulator, trips, fixed=FIXED)
    error = lambda r: sum(abs(r.values[n] - synthetic.TRUTH[n]) / synthetic.TRUTH[n] for n in CHECKED)
    assert error(naive) > 3 * error(result)


def test_logs_are_not_modified(trips, aligned):
    assert np.array_equal(trips[0].frame["batt_power_w"], aligned[0].frame["batt_power_w"])


def test_online_filter_follows_a_change(simulator, aligned, result):
    changed = synthetic.make_trips(simulator, {**synthetic.TRUTH, "crr": 0.0130}, count=25, seed=11, lag_s=0.6)
    changed = alignment.with_lag(changed, 0.6)
    history, theta, _ = online.track(simulator, changed, result, drift=0.3, fixed=FIXED)
    assert dict(zip(result.names, theta))["crr"] > result.values["crr"] + 0.0012
    assert abs(history["bias_z"].iloc[0]) > 3  # the first trip after the change raises the alarm
    assert history["energy_error_pct"].tail(8).abs().mean() < history["static_energy_error_pct"].tail(8).abs().mean()

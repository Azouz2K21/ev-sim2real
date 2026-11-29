import numpy as np
import pytest

from evsim2real.physics import battery, powertrain, road_load, thermal
from evsim2real.signals import convert


def test_unknown_unit_conversion_raises():
    assert convert(np.array([36.0]), "km/h", "m/s")[0] == pytest.approx(10.0)
    with pytest.raises(ValueError):
        convert(np.array([1.0]), "furlong", "m")


def test_road_load_directions(vehicle):
    p = vehicle.values()
    uphill = road_load.forces(15.0, 0.0, 0.05, 20.0, 0.0, 0.0, p)
    downhill = road_load.forces(15.0, 0.0, -0.05, 20.0, 0.0, 0.0, p)
    assert uphill["gravity"] > 0 > downhill["gravity"]
    still, fast = (road_load.forces(v, 0.0, 0.0, 20.0, 0.0, 0.0, p)["aero"] for v in (10.0, 20.0))
    assert fast == pytest.approx(4 * still)
    headwind = road_load.forces(10.0, 0.0, 0.0, 20.0, 0.0, 5.0, p)["aero"]
    assert headwind > still
    cold = road_load.forces(15.0, 0.0, 0.0, -10.0, 0.0, 0.0, p)["rolling"]
    assert cold > road_load.forces(15.0, 0.0, 0.0, 30.0, 0.0, 0.0, p)["rolling"]


def test_drivetrain_never_creates_energy(vehicle):
    p = vehicle.values()
    speed = np.linspace(0, 35, 200)
    for wheel_power in (30000.0, -30000.0):
        out = powertrain.drive(np.full_like(speed, wheel_power) * (speed > 0), speed, p)
        assert np.all(out["loss_w"] >= 0)
        moving = speed > 0
        if wheel_power > 0:
            assert np.all(out["electric_w"][moving] >= wheel_power)
        else:
            assert np.all(np.abs(out["electric_w"][moving]) <= abs(wheel_power))


def test_battery_current_solves_the_power_equation(vehicle):
    p = vehicle.values()
    power = np.array([-20000.0, 0.0, 5000.0, 60000.0])
    current = battery.current_from_power(power, 0.6, p)
    terminal = battery.ocv(0.6, p) - current * p["battery_resistance_ohm"]
    assert np.allclose(terminal * current, power)


def test_voltage_fit_stays_flat_where_there_is_no_data():
    rng = np.random.default_rng(0)
    soc = rng.uniform(0.45, 0.95, 5000)
    current = rng.uniform(-50, 150, 5000)
    voltage = 340 + 50 * soc - 0.1 * current + rng.normal(0, 0.5, 5000)
    fitted = battery.fit_voltage_model(soc, current, voltage)
    assert fitted["battery_resistance_ohm"] == pytest.approx(0.1, abs=0.01)
    assert min(fitted["ocv_v"]) > 320  # no data below 45 %: must not collapse towards zero


def test_thermal_fit_recovers_known_node():
    rng = np.random.default_rng(1)
    segments = []
    for _ in range(4):
        heat = np.repeat(rng.uniform(0, 8000, 20), 60)
        coolant = np.full(len(heat), 20.0)
        temperature = thermal.simulate_node(heat, coolant, 20.0, 2e-5, 600.0)
        segments.append((heat, coolant, temperature + rng.normal(0, 0.2, len(heat))))
    fitted = thermal.fit_node(segments)
    assert fitted["gain_k_per_j"] == pytest.approx(2e-5, rel=0.1)
    assert fitted["tau_s"] == pytest.approx(600.0, rel=0.15)

"""The whole pipeline, end to end, on synthetic data."""
import json

import pytest

from evsim2real import continuous
from evsim2real.calibrate import registry
from evsim2real.pipeline import Pipeline, PreflightFailed

from conftest import ROOT


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    out = tmp_path_factory.mktemp("run")
    pipeline = Pipeline(ROOT / "configs" / "demo.yaml", out_dir=out, quick=True, log=lambda *_: None)
    return pipeline.run(), out


def test_writes_report_and_figures(run):
    results, out = run
    assert (out / "report.html").stat().st_size > 50_000
    assert len(list((out / "figures").glob("*.png"))) >= 7
    assert json.loads((out / "summary.json").read_text())["data"]["trips"] == 40


def test_calibration_beats_the_untuned_model_on_unseen_trips(run):
    table = run[0]["verification"]["test_set"]
    assert table["calibrated physics"]["energy_error_median_pct"] < 0.3 * table["untuned physics"][
        "energy_error_median_pct"]
    assert all(g["passed"] for g in run[0]["verification"]["gates"])


def test_custom_simulator_is_tuned_too(tmp_path):
    pipeline = Pipeline(ROOT / "configs" / "demo.yaml", out_dir=tmp_path, quick=True, log=lambda *_: None,
                        simulator=f"{ROOT / 'examples' / 'my_simulator.py'}:ConstantEfficiency")
    results = pipeline.run(until="verify")
    table = results["verification"]["test_set"]
    assert table["calibrated physics"]["power_rmse_kw"] < table["untuned physics"]["power_rmse_kw"]


def test_new_logs_adjust_the_parameters_over_time(run, tmp_path):
    results, out = run
    registry_path = out.parent / "demo_registry.jsonl"
    later = Pipeline(ROOT / "configs" / "demo_update.yaml", out_dir=tmp_path, log=lambda *_: None)
    before = registry.latest_passed(registry_path, later.vehicle.name, later.simulator.name)
    entry = continuous.update(later, registry_path, log=lambda *_: None)
    assert entry["passed"] and entry["parent"] == before["version"]
    assert entry["parameters"]["crr"] > before["parameters"]["crr"] + 0.001  # softer tyres were noticed
    assert entry["metrics"]["energy_error_median_pct"] < entry["metrics"]["without_updating_median_pct"]
    with pytest.raises(ValueError, match="already been used"):
        continuous.update(later, registry_path, log=lambda *_: None)
    # a batch that mostly repeats old drives teaches only from the new one
    overlap = later.load_trips()
    newer = Pipeline(ROOT / "configs" / "demo_update.yaml", out_dir=tmp_path, log=lambda *_: None)
    newer.config["dataset"] = {**newer.config["dataset"], "trips": 1, "seed": 99}
    mixed = overlap[1:] + newer.load_trips()
    later.load_trips = lambda: mixed
    assert continuous.update(later, registry_path, log=lambda *_: None)["trips"] == 1


def test_registry_holds_the_verified_parameters(run):
    results, out = run
    first = registry.history(out.parent / "demo_registry.jsonl")[0]
    fitted = {row["parameter"]: row["estimate"] for row in results["calibration"]["parameters"]}
    assert first["parameters"] == pytest.approx(fitted)
    assert first["trips"] == results["data"]["split"]["train"]
    assert first["passed"] == all(g["passed"] for g in results["verification"]["parameter_gates"])


def test_stops_before_tuning_when_the_check_fails(tmp_path):
    pipeline = Pipeline(ROOT / "configs" / "demo.yaml", out_dir=tmp_path, log=lambda *_: None)
    pipeline.vehicle.identity["vehicle_ids"] = ["some other car"]
    with pytest.raises(PreflightFailed):
        pipeline.run()
    assert "calibration" not in pipeline.results
    assert (tmp_path / "preflight.json").exists()

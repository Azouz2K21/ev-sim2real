import pandas as pd
import yaml

from evsim2real.data import adapters


def write_log(tmp_path, rows, mapping):
    pd.DataFrame(rows).to_csv(tmp_path / "log.csv", index=False)
    (tmp_path / "map.yaml").write_text(yaml.safe_dump(mapping), encoding="utf-8")
    return adapters.load_csv(tmp_path / "log.csv", tmp_path / "map.yaml")


def rows_for(names_and_starts, column):
    return [{"trip": name, column: start + i, "v": 10.0} for name, start in names_and_starts for i in range(20)]


MAPPING = {"trip_column": "trip", "time": {"column": "t"}, "signals": {"speed_mps": {"column": "v"}}}


def test_trips_follow_their_time_stamps_not_their_names(tmp_path):
    rows = rows_for([("trip10", 300), ("trip2", 100), ("trip1", 200)], "t")
    trips = write_log(tmp_path, rows, MAPPING)
    ordered = sorted(trips, key=lambda t: t.start_day)
    assert [t.trip_id.split("-")[0] for t in ordered] == ["trip2", "trip1", "trip10"]


def test_relative_clocks_keep_file_order(tmp_path):
    rows = rows_for([("trip9", 0), ("trip10", 0), ("trip11", 0)], "t")
    trips = write_log(tmp_path, rows, MAPPING)
    assert [t.trip_id.split("-")[0] for t in sorted(trips, key=lambda t: t.start_day)] == [
        "trip9", "trip10", "trip11"]


def test_start_column_decides_when_named(tmp_path):
    rows = rows_for([("a", 0), ("b", 0)], "t")
    for row in rows:
        row["began"] = "2026-03-02" if row["trip"] == "a" else "2026-03-01"
    trips = write_log(tmp_path, rows, {**MAPPING, "start_column": "began"})
    assert [t.trip_id[0] for t in sorted(trips, key=lambda t: t.start_day)] == ["b", "a"]

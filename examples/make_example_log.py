"""Write a CSV the way another logger might (km/h, percent, negative discharge current), to
show how to bring your own data:

    python examples/make_example_log.py
    python -m evsim2real check -c configs/csv_example.yaml
"""
from pathlib import Path

import pandas as pd

from evsim2real.data import synthetic
from evsim2real.simulator import PhysicsSimulator
from evsim2real.vehicle import Vehicle

ROOT = Path(__file__).resolve().parents[1]


def main(path=ROOT / "runs" / "example_log.csv"):
    simulator = PhysicsSimulator(Vehicle.load(ROOT / "configs" / "leaf_2013.yaml"))
    trips = synthetic.make_trips(simulator, synthetic.TRUTH, count=24, seconds=600, lag_s=0.6, seed=3)
    tables = []
    for number, trip in enumerate(trips):
        f = trip.frame
        tables.append(pd.DataFrame({
            "TripNo": number, "t_ms": f["time_s"] * 1000, "VehSpd_kph": f["speed_mps"] * 3.6,
            "Alt_m": f["elevation_m"], "OAT_C": f["ambient_c"], "PackV": f["batt_voltage_v"],
            "PackI": -f["batt_current_a"], "SOC_pct": f["soc"] * 100,
            "HeaterW": f["heater_w"], "ACW": f["ac_w"]}))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    pd.concat(tables).to_csv(path, index=False)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()

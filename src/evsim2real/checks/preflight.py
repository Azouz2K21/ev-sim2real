"""Gate before any tuning: do the simulator, controller, vehicle profile and logs describe
the same thing? Tuning against mismatched data produces confident nonsense, so a FAIL stops
the pipeline.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from ..calibrate.fit import TARGET, required_columns, stack
from ..data import alignment
from ..physics import battery
from ..signals import SIGNALS

PASS, WARN, FAIL = "PASS", "WARN", "FAIL"
# what the closed loop can offer a controller
LOOP_OBSERVATIONS = {"speed_mps", "soc", "target_speed_mps", "target_accel_mps2", "grade",
                     "ambient_c", "elevation_m", "headwind_mps", "heater_w", "ac_w"}
ENVELOPE_SIGNALS = ("speed_mps", "accel_mps2", "grade", "ambient_c", "soc")


@dataclass
class Check:
    name: str
    status: str
    detail: str

    def as_dict(self):
        return asdict(self)


def worst(checks):
    statuses = {c.status for c in checks}
    return FAIL if FAIL in statuses else WARN if WARN in statuses else PASS


def check_contract(simulator, controller, trips):
    checks = []
    needed = set(required_columns(simulator))
    missing = sorted({c for t in trips for c in needed - set(t.frame.columns)})
    checks.append(Check("simulator inputs present in logs", FAIL if missing else PASS,
                        f"missing: {missing}" if missing else f"{len(needed)} signals found in every trip"))
    assumed = sorted({c for t in trips for c in t.meta.get("assumed", []) if c in needed})
    checks.append(Check("simulator inputs actually measured", WARN if assumed else PASS,
                        f"filled with defaults, not measured: {assumed}" if assumed else "all measured"))
    battery_needs = {"batt_current_a", "batt_voltage_v", "soc"}
    absent = sorted({c for t in trips for c in battery_needs - set(t.frame.columns)})
    checks.append(Check("logs carry the battery signals", FAIL if absent else PASS,
                        f"missing: {absent}" if absent else "current, voltage and state of charge present"))
    checks.append(Check("simulator produces the target", PASS if TARGET in simulator.outputs else FAIL,
                        f"outputs {TARGET}" if TARGET in simulator.outputs else f"must output {TARGET}"))
    if controller is not None:
        unmet = sorted(set(controller.requires) - LOOP_OBSERVATIONS)
        checks.append(Check("controller observations available", FAIL if unmet else PASS,
                            f"loop cannot supply: {unmet}" if unmet else f"supplies {len(controller.requires)}"))
    if not missing and not absent:
        try:
            out = simulator.predict(trips[0].frame, simulator.params())[TARGET]
            ok = len(out) == len(trips[0].frame) and np.all(np.isfinite(out))
            checks.append(Check("simulator runs on a logged trip", PASS if ok else FAIL,
                                "finite output, right length" if ok else "wrong length or non-finite output"))
        except KeyError as error:
            checks.append(Check("simulator runs on a logged trip", FAIL,
                                f"parameter or signal {error} is not defined in the profile or log"))
    return checks


def check_signals(trips):
    """Physical ranges catch most unit mistakes; acceleration catches km/h passed off as m/s."""
    checks, problems, notes = [], [], []
    names = sorted({c for t in trips for c in t.frame.columns if c in SIGNALS})
    for name in names:
        values = np.concatenate([t.frame[name].to_numpy(float) for t in trips if name in t.frame])
        spec = SIGNALS[name]
        outside = float(np.mean((values < spec.low) | (values > spec.high)))
        if not np.all(np.isfinite(values)):
            problems.append(f"{name}: non-finite values")
        elif outside > 0.01:
            problems.append(f"{name}: {outside:.1%} outside [{spec.low}, {spec.high}] {spec.unit}")
        elif outside > 0:
            notes.append(f"{name}: {outside:.3%} outside range")
    checks.append(Check("units and physical ranges", FAIL if problems else WARN if notes else PASS,
                        "; ".join(problems or notes) or f"{len(names)} signals within range"))
    if "accel_mps2" in names:
        accel = np.abs(np.concatenate([t.frame["accel_mps2"].to_numpy(float) for t in trips]))
        extreme = float(np.percentile(accel, 99.5))
        checks.append(Check("speed unit sanity", FAIL if extreme > 5.0 else PASS,
                            f"99.5th percentile acceleration {extreme:.1f} m/s^2"
                            + (" - is speed really in m/s?" if extreme > 5.0 else "")))
    steps_ok = all(np.allclose(np.diff(t.frame["time_s"]), 1.0) for t in trips)
    checks.append(Check("uniform 1 Hz time base", PASS if steps_ok else FAIL,
                        f"{len(trips)} trips" if steps_ok else "gaps or irregular steps after resampling"))
    return checks


def check_identity(simulator, trips):
    identity = simulator.vehicle.identity
    checks = []
    allowed = identity.get("vehicle_ids")
    if allowed:
        strangers = sorted({t.vehicle_id for t in trips} - set(map(str, allowed)))
        checks.append(Check("log vehicles match the profile", FAIL if strangers else PASS,
                            f"not covered by profile {simulator.vehicle.name}: {strangers}" if strangers
                            else f"vehicles {sorted({t.vehicle_id for t in trips})} are {identity.get('model')}"))
    voltage_range = identity.get("pack_voltage_range_v")
    if voltage_range and all("batt_voltage_v" in t.frame for t in trips):
        median = float(np.median(np.concatenate([t.frame["batt_voltage_v"] for t in trips])))
        inside = voltage_range[0] <= median <= voltage_range[1]
        checks.append(Check("pack voltage matches the profile", PASS if inside else FAIL,
                            f"median {median:.0f} V, profile {voltage_range[0]}-{voltage_range[1]} V"))
    rated = identity.get("battery_capacity_ah")
    if rated and all({"soc", "batt_current_a"} <= set(t.frame.columns) for t in trips):
        for vehicle in sorted({t.vehicle_id for t in trips}):
            estimate = battery.estimate_capacity([t for t in trips if t.vehicle_id == vehicle])
            if estimate is None:
                checks.append(Check(f"battery capacity, vehicle {vehicle}", WARN,
                                    "no trip uses enough charge to estimate it"))
                continue
            gap = estimate["capacity_ah"] / rated - 1
            checks.append(Check(
                f"battery capacity, vehicle {vehicle}",
                WARN if abs(gap) > identity.get("capacity_tolerance", 0.2) else PASS,
                f"log implies {estimate['capacity_ah']:.0f} Ah per 100 % SoC vs {rated:.0f} Ah nameplate "
                f"({gap:+.0%}, {estimate['trips_used']} trips): wear, or SoC defined on a narrower window"))
    return checks


def check_power_consistency(simulator, trips):
    """Sign convention and order-of-magnitude agreement between model and log."""
    params = simulator.params()
    data = stack(trips, required_columns(simulator))
    model = simulator.predict(data, params)[TARGET]
    logged = data[TARGET]
    correlation = float(np.corrcoef(model, logged)[0, 1])
    ratio = float(np.sum(model) / np.sum(logged)) if np.sum(logged) else float("nan")
    return [
        Check("current sign convention (discharge positive)", PASS if correlation > 0.3 else FAIL,
              f"correlation of modelled and logged power {correlation:+.2f}"),
        Check("untuned model is in the right ballpark", PASS if 0.6 <= ratio <= 1.6 else FAIL,
              f"untuned / logged net energy = {ratio:.2f} (accepted 0.6-1.6; outside suggests "
              "wrong vehicle or units)"),
    ]


def check_alignment(simulator, trips):
    info = alignment.estimate_lag(simulator, trips)
    lag = info["lag_s"]
    status = FAIL if abs(lag) >= 2.9 else WARN if abs(lag) > 0.2 else PASS
    detail = (f"electrical signals lag motion by {lag:+.1f} s (correlation "
              f"{info['correlation_uncorrected']:.3f} -> {info['correlation']:.3f} once corrected)")
    return [Check("time alignment of motion and electrical logs", status, detail)], info


def check_envelope(reference, others: dict):
    """How much of each other data set lies outside what the model was tuned on?"""
    checks, table = [], {}
    limits = {}
    for name in ENVELOPE_SIGNALS:
        if all(name in t.frame for t in reference):
            values = np.concatenate([t.frame[name] for t in reference])
            limits[name] = (float(np.percentile(values, 0.5)), float(np.percentile(values, 99.5)))
    for label, trips in others.items():
        shares = {}
        for name, (low, high) in limits.items():
            values = np.concatenate([t.frame[name] for t in trips])
            shares[name] = float(np.mean((values < low) | (values > high)))
        table[label] = shares
        bad = {k: f"{v:.0%}" for k, v in shares.items() if v > 0.10}
        checks.append(Check(f"operating envelope: {label} vs tuning data", WARN if bad else PASS,
                            f"outside the tuned range: {bad} (extrapolation)" if bad
                            else "at most 10 % of any signal outside the tuned range"))
    return checks, {"limits": limits, "outside": table}


def check_excitation(simulator, trips):
    """Can these logs actually tell the tunable parameters apart?"""
    params = simulator.params()
    tunable = simulator.tunable()
    data = stack(trips, required_columns(simulator))
    base = simulator.predict(data, params)[TARGET]
    columns = []
    for p in tunable:
        step = 0.1 * p.prior_std
        changed = simulator.predict(data, {**params, p.name: p.value + step})[TARGET]
        columns.append((changed - base) / step * p.prior_std)  # watts per prior standard deviation
    jacobian = np.column_stack(columns)
    effect = np.sqrt(np.mean(jacobian ** 2, axis=0))
    weak = [p.name for p, e in zip(tunable, effect) if e < 20.0]
    unit = jacobian / np.maximum(np.linalg.norm(jacobian, axis=0), 1e-12)
    cosine = np.abs(unit.T @ unit)
    twins = [f"{tunable[i].name} ~ {tunable[j].name} ({cosine[i, j]:.2f})"
             for i in range(len(tunable)) for j in range(i + 1, len(tunable)) if cosine[i, j] > 0.97]
    detail = []
    if weak:
        detail.append(f"barely affect power: {weak}")
    if twins:
        detail.append(f"nearly indistinguishable: {twins}")
    return [Check("logs can identify the tunable parameters", WARN if detail else PASS,
                  "; ".join(detail) or f"{len(tunable)} parameters each have a distinct effect")]


def run(simulator, controller, split):
    """All checks. Returns (checks, extras). Later checks are skipped if the contract fails."""
    everything = [t for part in split.values() for t in part]
    checks = check_contract(simulator, controller, everything)
    extras = {}
    if worst(checks) == FAIL:
        return checks, extras
    checks += check_signals(everything)
    checks += check_identity(simulator, everything)
    if worst(checks) == FAIL:
        return checks, extras
    checks += check_power_consistency(simulator, split["train"])
    if worst(checks) == FAIL:
        return checks, extras
    found, extras["alignment"] = check_alignment(simulator, split["train"])
    checks += found
    others = {k: v for k, v in split.items() if k != "train" and v}
    found, extras["envelope"] = check_envelope(split["train"], others)
    checks += found
    checks += check_excitation(simulator, split["train"])
    return checks, extras

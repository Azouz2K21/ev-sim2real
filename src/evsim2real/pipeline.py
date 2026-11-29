"""The pipeline: data -> pre-flight gate -> calibrate -> verify -> stress -> report.

Each stage is a method that reads what earlier stages stored on the object, so any of them can
be run and inspected on its own from a notebook.
"""
from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from . import continuous, thermal_study
from .calibrate import fit as fitting
from .calibrate import online, registry
from .checks import preflight
from .controller import Controller, DriverController, closed_loop
from .data import adapters, alignment, synthetic
from .data.trips import chronological_split
from .ml import noise, residual, scenarios, surrogate
from .physics import battery
from .plugins import load_class
from .simulator import PhysicsSimulator, Simulator
from .vehicle import Vehicle
from .verify import fastsim_check, metrics, plots, report, uncertainty


class PreflightFailed(RuntimeError):
    pass


class Pipeline:
    STAGES = ("load", "check", "align", "calibrate", "track", "hybrid", "verify", "noise",
              "stress", "thermal", "publish")

    def __init__(self, config_path, out_dir=None, simulator=None, controller=None, quick=False,
                 force=False, log=print):
        self.config_path = Path(config_path)
        self.config = yaml.safe_load(self.config_path.read_text(encoding="utf-8"))
        self.root = self.config_path.resolve().parent.parent
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.out = Path(out_dir) if out_dir else self.root / "runs" / stamp
        self.out.mkdir(parents=True, exist_ok=True)
        self.quick, self.force, self.log = quick, force, log
        self.results = {"config": self.config, "created": stamp}
        self.data = {}  # large objects used by the plots

        self.vehicle = Vehicle.load(self.path(self.config["vehicle"]))
        spec = simulator or self.config.get("simulator")
        cls = load_class(self.resolve_plugin(spec), Simulator) if spec else PhysicsSimulator
        self.simulator = cls(self.vehicle)
        self.controller_spec = controller or self.config.get("controller")

    def path(self, value):
        value = Path(value)
        return value if value.is_absolute() else self.root / value

    def resolve_plugin(self, spec):
        path_text, _, name = spec.rpartition(":")
        candidate = Path(path_text)
        if not candidate.is_file():
            candidate = self.path(path_text)
        return f"{candidate}:{name}"

    def make_controller(self, params, **options):
        if self.controller_spec:
            cls = load_class(self.resolve_plugin(self.controller_spec), Controller)
            return cls(self.simulator, params, **options) if issubclass(cls, DriverController) else cls()
        if not hasattr(self.simulator, "force_limits"):
            return None
        return DriverController(self.simulator, params, **options)

    def save_json(self, name, value):
        (self.out / name).write_text(json.dumps(value, indent=2, default=float), encoding="utf-8")

    # ------------------------------------------------------------------ stages
    def load_trips(self):
        source = self.config["dataset"]
        kind = source["kind"]
        if kind == "eved_leaf":
            trips = adapters.load_eved_leaf(self.path(source.get("data_dir", "data")))
        elif kind == "csv":
            trips = adapters.load_csv(self.path(source["path"]), self.path(source["mapping"]),
                                      source.get("vehicle_id", "custom"))
        elif kind == "synthetic":
            truth = {**synthetic.TRUTH, **source.get("truth", {})}
            trips = synthetic.make_trips(PhysicsSimulator(self.vehicle), truth,
                                         count=source.get("trips", 40), seconds=source.get("seconds", 600),
                                         seed=source.get("seed", self.config.get("seed", 0)),
                                         lag_s=source.get("lag_s", 0.6))
        else:
            raise ValueError(f"unknown dataset kind {kind!r}")
        return trips

    def load(self):
        kind = self.config["dataset"]["kind"]
        trips = self.load_trips()
        if len(trips) < 10:
            raise ValueError(f"only {len(trips)} usable trips; at least 10 are needed")
        self.split = chronological_split(trips, tuple(self.config.get("split", (0.7, 0.15, 0.15))))
        self.results["data"] = {
            "kind": kind, "trips": len(trips),
            "hours": sum(t.duration_s for t in trips) / 3600,
            "km": sum(t.distance_m for t in trips) / 1000,
            "vehicles": sorted({t.vehicle_id for t in trips}),
            "split": {k: len(v) for k, v in self.split.items()},
        }

    def check(self):
        controller = self.make_controller(self.simulator.params())
        checks, extras = preflight.run(self.simulator, controller, self.split)
        self.preflight_extras = extras
        verdict = preflight.worst(checks)
        self.results["preflight"] = {"verdict": verdict, "checks": [c.as_dict() for c in checks]}
        self.save_json("preflight.json", self.results["preflight"])
        for c in checks:
            self.log(f"  {c.status:4}  {c.name}: {c.detail}")
        if verdict == preflight.FAIL and not self.force:
            raise PreflightFailed("pre-flight checks failed; nothing was tuned (see preflight.json)")

    def align(self):
        info = self.preflight_extras.get("alignment") or alignment.estimate_lag(self.simulator, self.split["train"])
        self.split = {k: alignment.with_lag(v, info["lag_s"]) for k, v in self.split.items()}
        self.results["alignment"] = {k: info[k] for k in ("lag_s", "correlation", "correlation_uncorrected")}
        self.data["alignment"] = info
        self.log(f"  model output will be delayed by {info['lag_s']:+.1f} s to match the log")

    def battery_model(self, trips):
        """Open-circuit voltage, resistance and pack capacity learned from these trips only."""
        columns = [np.concatenate([t.frame[c].to_numpy(float) for t in trips])
                   for c in ("soc", "batt_current_a", "batt_voltage_v")]
        knots = self.config.get("ocv_knots", [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        voltage = battery.fit_voltage_model(*columns, knots=knots)
        pooled = battery.estimate_capacity(trips)
        fixed = {k: voltage[k] for k in ("ocv_soc", "ocv_v", "battery_resistance_ohm")}
        fixed["capacity_ah"] = pooled["capacity_ah"] if pooled else self.vehicle.constants["capacity_ah"]
        return voltage, fixed

    def calibrate(self):
        train = self.split["train"]
        voltage, self.fixed = self.battery_model(train)
        default = self.fixed["capacity_ah"]
        self.capacity = {}
        for vehicle in sorted({t.vehicle_id for part in self.split.values() for t in part}):
            own = battery.estimate_capacity([t for t in train if t.vehicle_id == vehicle])
            self.capacity[vehicle] = own["capacity_ah"] if own and own["trips_used"] >= 3 else default

        self.fit = fitting.fit(self.simulator, train, fixed=self.fixed)
        self.calibrated = self.simulator.params({**self.fixed, **self.fit.values})
        self.nominal = self.simulator.params(self.fixed)
        self.results["battery"] = {**voltage, "capacity_ah_by_vehicle": self.capacity}
        self.results["calibration"] = {
            "parameters": self.fit.summary(), "noise_sigma_w": self.fit.noise_sigma_w,
            "noise_correlation_time_s": self.fit.noise_tau_s, "samples": self.fit.samples,
            "correlation": self.fit.correlation().tolist(), "names": self.fit.names}
        for row in self.fit.summary():
            flag = "  AT LIMIT" if row["at_bound"] else "" if row["identified"] else "  not identified"
            self.log(f"  {row['parameter']:24s} {row['prior']:10.4g} -> {row['estimate']:10.4g} "
                     f"+- {row['std']:.2g}{flag}")

    def track(self):
        later = self.split["val"] + self.split["test"]
        history, theta, _ = online.track(
            self.simulator, later, self.fit, drift=self.config.get("online", {}).get("drift", 0.05),
            fixed=self.fixed)
        history.to_csv(self.out / "tracking.csv", index=False)
        self.data["tracking"] = history
        self.results["tracking"] = {
            "trips": len(history),
            "static_energy_error_median_pct": float(history["static_energy_error_pct"].abs().median()),
            "adaptive_energy_error_median_pct": float(history["energy_error_pct"].abs().median()),
            "drift_alarms": int((history["bias_z"].abs() > 3).sum()),
            "final": {n: float(v) for n, v in zip(self.fit.names, theta)}}
        r = self.results["tracking"]
        self.log(f"  each trip predicted before learning from it: median energy error "
                 f"{r['adaptive_energy_error_median_pct']:.1f}% adaptive, "
                 f"{r['static_energy_error_median_pct']:.1f}% fixed")

    def hybrid(self):
        self.residual = residual.ResidualModel(self.simulator, self.calibrated,
                                               seed=self.config.get("seed", 0))
        # one half of the validation trips picks the model, the other half sizes the intervals
        val = self.split["val"]
        self.selection, self.calibration_trips = (val[0::2], val[1::2]) if len(val) > 1 else (val, val)
        self.residual.fit(self.split["train"], self.selection)
        self.results["residual_model"] = self.residual.report
        r = self.residual.report
        self.log(f"  validation power RMSE: physics {r['validation_rmse_physics_w']:.0f} W, "
                 f"hybrid {r['validation_rmse_hybrid_w']:.0f} W")

    def params_for(self, base):
        return lambda trip: {**base, "capacity_ah": self.capacity.get(trip.vehicle_id, base["capacity_ah"])}

    def _physics(self, params, corrected=True):
        """Battery power on the time base of the log."""
        return lambda trip: alignment.delay(self.simulator.predict(trip.frame, params)["batt_power_w"],
                                            trip.meta.get("lag_s", 0.0) if corrected else 0.0)

    def verify(self):
        test = self.split["test"]
        power_hybrid = lambda trip: self.residual.predict(trip.frame, trip.meta.get("lag_s", 0.0))[0]
        variants = [("untuned physics", test, self._physics(self.nominal), self.nominal),
                    ("calibrated physics", test, self._physics(self.calibrated), self.calibrated),
                    ("calibrated + ML residual", test, power_hybrid, self.calibrated)]
        # ablations: what is each ingredient worth?
        flat = [type(t)(t.trip_id, t.vehicle_id, t.start_day, t.frame.assign(grade=0.0), t.meta) for t in test]
        variants.append(("calibrated, gravity ignored", flat, self._physics(self.calibrated), self.calibrated))
        variants.append(("calibrated, time offset ignored", test,
                         self._physics(self.calibrated, corrected=False), self.calibrated))
        if self.config.get("fastsim", True) and fastsim_check.available() \
                and self.results["data"]["kind"] == "eved_leaf":
            reference = fastsim_check.predict_all(test)
            variants.append(("FASTSim Leaf, untuned (reference)", test,
                             lambda trip: alignment.delay(reference[trip.trip_id], trip.meta.get("lag_s", 0.0)),
                             self.nominal))

        table, kept = {}, {}
        for name, trips, predict, params in variants:
            summary, per_trip, series = metrics.evaluate(trips, predict, self.params_for(params))
            table[name], kept[name] = summary, (per_trip, series)
            self.log(f"  {name:38s} energy err {summary['energy_error_median_pct']:5.1f}% (median)  "
                     f"power RMSE {summary['power_rmse_kw']:.2f} kW  R2 {summary['power_r2']:.3f}")
        # is each improvement larger than the luck of which trips ended up in the test set?
        gains = []
        for better, worse in (("calibrated physics", "untuned physics"),
                              ("calibrated + ML residual", "untuned physics"),
                              ("calibrated + ML residual", "calibrated physics"),
                              ("calibrated physics", "calibrated, gravity ignored"),
                              ("calibrated physics", "calibrated, time offset ignored")):
            found = metrics.paired_gain(kept[worse][0], kept[better][0])
            gains.append({"model": better, "over": worse, **found})
            energy, power = found["energy_error_median_pct"], found["power_rmse_kw"]
            self.log(f"  {better} over {worse}: energy {energy['gain']:+.1f} points "
                     f"[{energy['low']:+.1f}, {energy['high']:+.1f}], power {power['gain']:+.2f} kW "
                     f"[{power['low']:+.2f}, {power['high']:+.2f}]")
        final = "calibrated + ML residual"
        self.results["verification"] = {"test_set": table, "final_model": final, "gains": gains,
                                        "gates": metrics.apply_gates(table[final], self.config["gates"]),
                                        # the registry stores parameters, so they must pass on their own
                                        "parameter_gates": metrics.apply_gates(table["calibrated physics"],
                                                                               self.config["gates"])}
        kept[final][0].to_csv(self.out / "per_trip.csv", index=False)
        self.data["variants"] = kept

        val_power = {t.trip_id: power_hybrid(t) for t in self.calibration_trips}
        self.intervals = uncertainty.Intervals().fit(self.calibration_trips, val_power)
        test_power = {k: v["batt_power_w"] for k, v in kept[final][1].items()}
        self.results["uncertainty"] = self.intervals.coverage(test, test_power)
        u = self.results["uncertainty"]
        self.log(f"  90% intervals cover {u['power_samples_covered']:.0%} of test samples and "
                 f"{u['trip_energies_covered']:.0%} of test trip energies")

        everything = [t for part in self.split.values() for t in part]
        counts = pd.Series([t.vehicle_id for t in everything]).value_counts()
        if len(counts) >= 2 and counts.iloc[1] >= 20:
            source, other = counts.index[0], counts.index[1]
            own = [t for t in self.split["train"] if t.vehicle_id == source]
            unseen = [t for t in everything if t.vehicle_id == other]
            # nothing from the other car: battery model and delay are learned again from `own`
            _, fixed = self.battery_model(own)
            lag = alignment.estimate_lag(self.simulator, own)["lag_s"]
            own, unseen = alignment.with_lag(own, lag), alignment.with_lag(unseen, lag)
            refit = fitting.fit(self.simulator, own, fixed=fixed)
            untuned = self.simulator.params(fixed)
            params = self.simulator.params({**fixed, **refit.values})
            a, _, _ = metrics.evaluate(unseen, self._physics(untuned), lambda trip: untuned)
            b, _, _ = metrics.evaluate(unseen, self._physics(params), lambda trip: params)
            self.results["cross_vehicle"] = {"tuned_on": source, "tested_on": other, "untuned": a, "tuned": b}
            self.log(f"  tuned on car {source}, tested on car {other}: energy error "
                     f"{a['energy_error_median_pct']:.1f}% -> {b['energy_error_median_pct']:.1f}%")

    def noise(self):
        if self.results["data"]["kind"] != "eved_leaf":
            self.results["sensor_noise"] = None
            return
        raw = pd.read_parquet(self.path(self.config["dataset"].get("data_dir", "data")) / "leaf_raw.parquet")
        models, segments = noise.fit_eved(raw)
        rng = np.random.default_rng(self.config.get("seed", 0))
        table = {}
        for name, model in models.items():
            synthetic_runs = []
            for s in segments[name]:
                run = model.apply(np.full(len(s), np.median(s) + rng.uniform(0, model.step)), rng)
                run = run[np.isfinite(run)]
                if len(run) > 2:
                    synthetic_runs.append(run)
            table[name] = {"model": model.as_dict(), "real": noise.describe(segments[name], model.step),
                           "synthetic": noise.describe(synthetic_runs, model.step)}
            self.data.setdefault("noise", {})[name] = (segments[name], synthetic_runs, model)
        self.results["sensor_noise"] = table

    def stress(self):
        if not hasattr(self.simulator, "force_limits"):
            self.log("  simulator has no step()/force_limits(): closed-loop and stress stages skipped")
            return
        params = self.calibrated
        controller = self.make_controller(params)
        rows = []
        trips = self.split["test"][: 8 if self.quick else None]
        for trip in trips:
            out = closed_loop(self.simulator, controller, trip.frame, self.params_for(params)(trip), substeps=2)
            error = out["speed_mps"] - out["target_speed_mps"]
            logged = trip.frame["batt_power_w"].sum()
            rows.append({"speed_rmse_mps": float(np.sqrt(np.mean(error ** 2))),
                         "speed_max_error_mps": float(error.abs().max()),
                         "energy_error_pct": float(100 * (out["batt_power_w"].sum() - logged) / max(abs(logged), 720000))})
        loop = pd.DataFrame(rows)
        self.results["closed_loop"] = {
            "trips": len(loop), "speed_rmse_mps": float(loop["speed_rmse_mps"].mean()),
            "speed_max_error_mps": float(loop["speed_max_error_mps"].max()),
            "energy_error_median_pct": float(loop["energy_error_pct"].abs().median())}
        self.log(f"  closed loop on {len(loop)} test trips: speed RMSE {loop['speed_rmse_mps'].mean():.3f} m/s")

        rare, drives, info = scenarios.rare_scenarios(self.split["train"], seed=self.config.get("seed", 0))
        rare.to_csv(self.out / "rare_scenarios.csv", index=False)
        outcomes = []
        for frame in drives:
            frame["soc"] = 0.8
            out = closed_loop(self.simulator, self.make_controller(params), frame, params, substeps=2)
            error = (out["speed_mps"] - out["target_speed_mps"]).abs()
            outcomes.append({"tracking_p95_mps": float(error.quantile(0.95)),
                             "peak_current_a": float(out["batt_current_a"].max()),
                             "soc_used": float(out["soc"].iloc[0] - out["soc"].iloc[-1])})
        self.results["rare_scenarios"] = {
            "generated": len(rare), "requested": info["requested"], "verified_rare": info["verified_rare"],
            "current_limit_exceeded": int(sum(o["peak_current_a"] > params["max_current_a"] for o in outcomes)),
            "speed_not_tracked": int(sum(o["tracking_p95_mps"] > 1.0 for o in outcomes))}
        self.data["rare"] = (pd.DataFrame([scenarios.describe_trip(t) for t in self.split["train"]]), rare)

        options = self.config.get("falsification", {})
        iterations = 3 if self.quick else options.get("iterations", 8)
        population = 4 if self.quick else options.get("population", 6)
        middle = sorted(self.split["test"], key=lambda t: t.duration_s)[len(self.split["test"]) // 2]
        base = middle.frame.iloc[:420].reset_index(drop=True)
        requirements = scenarios.default_requirements(params)
        found = [scenarios.falsify(r, base, self.simulator, self.make_controller(params), params,
                                   iterations, population) for r in requirements]
        self.results["falsification"] = found
        for f in found:
            self.log(f"  requirement '{f['requirement']}': worst {f['worst_value']:.3g} {f['unit']} "
                     f"(limit {f['limit']:.3g}) {'VIOLATED' if f['violated'] else 'held'}")

        current = next(f for f in found if f["requirement"] == "battery current within limit")
        if current["violated"] and not self.controller_spec:
            # fix, then verify the fix against the same requirement with a fresh search
            limit = 0.97 * params["max_current_a"]
            protected = self.make_controller(params, current_limit_a=limit)
            again = scenarios.falsify(requirements[1], base, self.simulator, protected, params,
                                      iterations, population, seed=1)
            same = scenarios.run_scenario(list(current["scenario"].values()), base, self.simulator,
                                          protected, params)
            self.results["fix_verification"] = {
                "before_a": current["worst_value"], "after_same_scenario_a": same["peak_current_a"],
                "after_new_search_a": again["worst_value"], "limit_a": params["max_current_a"],
                "violated_after": again["violated"]}
            self.data["fix"] = (base, current["scenario"], params, limit)
            self.log(f"  with current protection: {same['peak_current_a']:.0f} A in the same scenario, "
                     f"{again['worst_value']:.0f} A worst found by a new search")

        sizes = self.config.get("surrogate", {})
        predict, big_x, big_y, described = surrogate.build(
            base, self.simulator, self.make_controller(params), params,
            train=80 if self.quick else sizes.get("train", 320),
            test=30 if self.quick else sizes.get("test", 80),
            select=15 if self.quick else sizes.get("select", 40), seed=self.config.get("seed", 0))
        described["confirmed"] = [surrogate.screen_and_confirm(
            r, big_x, big_y, base, self.simulator, self.make_controller(params), params)
            for r in requirements]
        self.results["surrogate"] = described
        self.log(f"  surrogate: {described['speedup']:.0f}x faster than the full simulation, "
                 f"R2 {min(described['r2'].values()):.3f}-{max(described['r2'].values()):.3f}")

    def thermal(self):
        options = self.config.get("thermal") or {}
        data_dir = self.path(options.get("data_dir", "data"))
        if not options.get("enabled") or not list((data_dir / "tum").glob("*.parquet")):
            self.log("  thermal study skipped (disabled, or run `evsim2real fetch` first)")
            return
        vehicle = Vehicle.load(self.path(options["vehicle"]))
        trips = adapters.load_tum(data_dir)
        simulator = PhysicsSimulator(vehicle)
        identity = preflight.check_identity(simulator, trips)
        if preflight.worst(identity) == preflight.FAIL and not self.force:
            raise PreflightFailed("thermal logs do not match the thermal vehicle profile")
        self.results["thermal"], self.data["thermal"] = thermal_study.run(simulator, trips, log=self.log)
        self.results["thermal"]["identity_checks"] = [c.as_dict() for c in identity]

    def publish(self):
        verification = self.results["verification"]
        # store exactly what was verified: the batch fit, learned from the training trips
        state = continuous.state_of(self.simulator.name, self.fit, self.fit.theta(), self.fit.covariance,
                                    self.fixed, self.capacity, self.results["alignment"]["lag_s"])
        passed = all(g["passed"] for g in verification["parameter_gates"])
        entry = registry.register(
            self.out.parent / self.config.get("registry", "registry.jsonl"), self.vehicle.name,
            self.split["train"], state, verification["test_set"]["calibrated physics"], passed, "full run")
        self.results["registry_version"] = entry["version"]
        self.results["registry_promoted"] = passed
        failed = [g["metric"] for g in verification["parameter_gates"] if not g["passed"]]
        self.log(f"  registry version {entry['version']}: "
                 + ("parameters promoted" if passed else f"recorded but NOT promoted, physics alone misses {failed}"))
        figures = plots.make_all(self, self.out / "figures")
        self.results["figures"] = [f.name for f in figures]
        self.save_json("summary.json", self.results)
        report.write(self.results, self.out)

    # ------------------------------------------------------------------ run
    def run(self, until=None):
        for name in self.STAGES:
            self.log(f"[{name}]")
            started = time.perf_counter()
            getattr(self, name)()
            self.log(f"  done in {time.perf_counter() - started:.1f} s")
            if name == until:
                break
        return self.results

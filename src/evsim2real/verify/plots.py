"""Telemetry and metric figures. Colour follows the model, the same in every figure."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from ..controller import DriverController, closed_loop  # noqa: E402
from ..ml.scenarios import apply_point  # noqa: E402

INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
HYBRID, UNTUNED, THIRD, NEUTRAL = "#257de0", "#f47230", "#00b894", "#c2c2c2"

STYLE = {
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.dpi": 130,
    "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": NEUTRAL, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "lines.linewidth": 1.4,
    "legend.frameon": False,
}
# legends sit on the title line, to the right, so they never cover data
ABOVE = {"loc": "lower right", "bbox_to_anchor": (1.0, 1.0), "borderaxespad": 0.2}


def _save(figure, directory, name):
    path = Path(directory) / name
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)
    return path


def telemetry(pipe, out):
    test = pipe.split["test"]
    trip = sorted(test, key=lambda t: t.distance_m)[int(0.75 * (len(test) - 1))]
    f = trip.frame
    final = pipe.data["variants"]["calibrated + ML residual"][1][trip.trip_id]
    plain = pipe.data["variants"]["untuned physics"][1][trip.trip_id]
    low, high = pipe.intervals.power_band(final["batt_power_w"])
    time = f["time_s"] / 60
    figure, axes = plt.subplots(6, 1, figsize=(10, 12), sharex=True,
                                gridspec_kw={"height_ratios": [1, 0.8, 1.8, 1, 1, 0.9]})
    axes[0].plot(time, f["speed_mps"] * 3.6, color=INK)
    axes[0].set_title(f"Inputs and battery telemetry, held-out trip {trip.trip_id} (km/h)")
    axes[1].plot(time, f["elevation_m"], color=INK)
    axes[1].set_title("Road elevation (m)")
    axes[2].fill_between(time, low / 1000, high / 1000, color=HYBRID, alpha=0.15, lw=0, label="90 % interval")
    axes[2].plot(time, f["batt_power_w"] / 1000, color=INK, label="logged")
    axes[2].plot(time, plain["batt_power_w"] / 1000, color=UNTUNED, lw=0.9, label="untuned physics")
    axes[2].plot(time, final["batt_power_w"] / 1000, color=HYBRID, label="calibrated + ML")
    axes[2].set_title("Battery power (kW, discharge positive)")
    axes[2].legend(ncol=4, **ABOVE)
    for axis, column, title in ((axes[3], "batt_current_a", "Battery current (A)"),
                                (axes[4], "batt_voltage_v", "Battery voltage (V)"),
                                (axes[5], "soc", "State of charge (fraction)")):
        axis.plot(time, f[column], color=INK, label="logged")
        axis.plot(time, final[column], color=HYBRID, label="calibrated + ML")
        axis.set_title(title)
    axes[3].legend(ncol=2, **ABOVE)
    axes[5].set_xlabel("minutes")
    figure.tight_layout()
    return _save(figure, out, "telemetry.png")


def ladder(pipe, out):
    table = pipe.results["verification"]["test_set"]
    names = list(table)
    figure, axes = plt.subplots(1, 2, figsize=(11, 0.45 * len(names) + 1.4), sharey=True)
    for axis, key, title, unit in ((axes[0], "energy_error_median_pct", "Trip energy error, median", "%"),
                                   (axes[1], "power_rmse_kw", "Battery power RMSE", " kW")):
        values = [table[n][key] for n in names]
        colours = [HYBRID if n == pipe.results["verification"]["final_model"] else NEUTRAL for n in names]
        axis.barh(names, values, color=colours, height=0.6)
        for i, v in enumerate(values):
            axis.text(v, i, f" {v:.1f}{unit}", va="center", color=INK)
        axis.set_title(title)
        axis.set_xlim(0, max(values) * 1.2)
        axis.grid(axis="y", visible=False)
    axes[0].invert_yaxis()
    figure.suptitle("Sim-to-real gap on held-out trips (lower is better)", x=0.01, ha="left", fontweight="bold")
    figure.tight_layout()
    return _save(figure, out, "sim_to_real_gap.png")


def parity(pipe, out):
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharex=True, sharey=True)
    for axis, name, colour in ((axes[0], "untuned physics", UNTUNED),
                               (axes[1], "calibrated + ML residual", HYBRID)):
        table = pipe.data["variants"][name][0]
        x, y = table["energy_wh"] / 1000, table["energy_sim_wh"] / 1000
        limit = [min(x.min(), y.min()) - 0.1, max(x.max(), y.max()) + 0.1]
        axis.plot(limit, limit, color=NEUTRAL, lw=1)
        axis.scatter(x, y, s=28, color=colour, edgecolor="white", linewidth=0.8)
        axis.set_title(name)
        axis.set_xlabel("logged trip energy (kWh)")
    axes[0].set_ylabel("simulated trip energy (kWh)")
    figure.tight_layout()
    return _save(figure, out, "energy_parity.png")


def by_temperature(pipe, out):
    figure, axis = plt.subplots(figsize=(9, 3.6))
    for name, colour, label in (("untuned physics", UNTUNED, "untuned physics"),
                                ("calibrated + ML residual", HYBRID, "calibrated + ML")):
        table = pipe.data["variants"][name][0]
        axis.scatter(table["ambient_c"], table["energy_error_pct"], s=26, color=colour,
                     edgecolor="white", linewidth=0.8, label=label)
    axis.axhline(0, color=NEUTRAL, lw=1)
    axis.set_xlabel("mean outside temperature (°C)")
    axis.set_ylabel("trip energy error (%)")
    axis.set_title("Error against temperature, held-out trips")
    axis.legend(ncol=2, **ABOVE)
    return _save(figure, out, "error_by_temperature.png")


def parameters(pipe, out):
    history = pipe.data["tracking"]
    names = pipe.fit.names
    columns = 2
    rows = (len(names) + columns) // columns
    figure, axes = plt.subplots(rows, columns, figsize=(11, 1.9 * rows), sharex=True)
    order = np.arange(len(history))
    for axis, name in zip(axes.flat, names):
        value, spread = history[name], history[f"{name}_std"]
        axis.fill_between(order, value - 2 * spread, value + 2 * spread, color=HYBRID, alpha=0.15, lw=0)
        axis.plot(order, value, color=HYBRID)
        axis.axhline(pipe.fit.values[name], color=MUTED, lw=0.9, ls="--")
        axis.set_title(name)
    spare = list(axes.flat)[len(names):]
    spare[0].plot(order, history["ambient_c"], color=INK)
    spare[0].set_title("outside temperature (°C)")
    for axis in spare[1:]:
        axis.set_visible(False)
    for column in axes.T:
        last = [a for a in column if a.get_visible()][-1]
        last.set_xlabel("trip number, in time order")
        last.tick_params(labelbottom=True)
    figure.suptitle("Parameters tracked trip by trip (band: ±2 standard deviations; dashed: batch fit)",
                    x=0.01, ha="left", fontweight="bold")
    figure.tight_layout()
    return _save(figure, out, "parameter_tracking.png")


def correlation(pipe, out):
    names = pipe.fit.names
    matrix = pipe.fit.correlation()
    cmap = LinearSegmentedColormap.from_list("diverging", ["#257de0", "#efefef", "#ec4647"])
    figure, axis = plt.subplots(figsize=(6.6, 5.4))
    image = axis.imshow(matrix, cmap=cmap, vmin=-1, vmax=1)
    axis.set_xticks(range(len(names)), names, rotation=40, ha="right")
    axis.set_yticks(range(len(names)), names)
    axis.grid(False)
    for i in range(len(names)):
        for j in range(len(names)):
            axis.text(j, i, f"{matrix[i, j]:+.1f}", ha="center", va="center", fontsize=7, color=INK)
    figure.colorbar(image, ax=axis, shrink=0.8)
    axis.set_title("Correlation between parameter estimates")
    return _save(figure, out, "parameter_correlation.png")


def lag_curve(pipe, out):
    info = pipe.data["alignment"]
    figure, axis = plt.subplots(figsize=(8, 3.2))
    axis.plot(info["lags_s"], info["scores"], color=INK)
    axis.axvline(info["lag_s"], color=HYBRID)
    axis.text(info["lag_s"], min(info["scores"]), f" best: {info['lag_s']:+.1f} s", color=INK)
    axis.set_xlabel("delay of electrical signals relative to motion (s)")
    axis.set_ylabel("correlation")
    axis.set_title("Time alignment of modelled and logged power")
    return _save(figure, out, "time_alignment.png")


def sensor_noise(pipe, out):
    data = pipe.data.get("noise")
    if not data:
        return None
    figure, axes = plt.subplots(len(data), 2, figsize=(10, 2.8 * len(data)), squeeze=False)
    for row, (name, (real, synthetic, model)) in zip(axes, data.items()):
        a = np.concatenate([s - np.median(s) for s in real])
        b = np.concatenate([s - np.median(s) for s in synthetic])
        width = max(model.step, 0.1)
        span = np.percentile(np.abs(a), 98) + width
        bins = np.arange(-span, span + width, width) - width / 2
        row[0].hist(a, bins, density=True, histtype="step", color=INK, label="logged at standstill")
        row[0].hist(b, bins, density=True, histtype="step", color=HYBRID, label="synthetic")
        row[0].set_title(f"{name}: noise distribution")
        row[0].legend()
        clean = np.linspace(-2, 2, 200) * 4 * model.sigma
        noisy = model.apply(clean, np.random.default_rng(1))
        row[1].plot(clean, color=INK, label="clean simulator output")
        row[1].plot(noisy, color=HYBRID, lw=0.9, label="as a sensor would log it")
        row[1].set_title(f"{name}: noise added to a ramp")
        row[1].legend()
    figure.tight_layout()
    return _save(figure, out, "sensor_noise.png")


def fix_check(pipe, out):
    if "fix" not in pipe.data:
        return None
    base, scenario, params, limit = pipe.data["fix"]
    figure, axes = plt.subplots(2, 1, figsize=(10, 5.6), sharex=True)
    for colour, label, options in ((UNTUNED, "baseline controller", {}),
                                   (HYBRID, "with current protection", {"current_limit_a": limit})):
        controller = DriverController(pipe.simulator, params, **options)
        frame, loaded = apply_point(scenario, base, params)
        result = closed_loop(pipe.simulator, controller, frame, loaded, substeps=2)
        result = result[result["soc"] > 0]  # nothing happens on an empty battery
        axes[0].plot(result["batt_current_a"], color=colour, label=label)
        axes[1].plot(result["speed_mps"] * 3.6, color=colour, label=label)
    axes[1].plot(frame["speed_mps"] * 3.6, color=INK, lw=0.9, ls="--", label="requested")
    axes[0].axhline(params["max_current_a"], color="#dc3c3d", lw=1.2)
    axes[0].text(1.0, params["max_current_a"], " limit", transform=axes[0].get_yaxis_transform(),
                 va="center", color=INK)
    axes[0].set_title("Worst scenario found: battery current (A)")
    axes[1].set_title("Speed (km/h)")
    axes[1].set_xlabel("seconds")
    axes[0].legend(ncol=2, **ABOVE)
    axes[1].legend(ncol=3, **ABOVE)
    figure.tight_layout()
    return _save(figure, out, "falsification_fix.png")


def rare(pipe, out):
    if "rare" not in pipe.data:
        return None
    real, generated = pipe.data["rare"]
    figure, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    pairs = (("ambient_c", "hvac_w"), ("mean_speed_mps", "mean_abs_grade"), ("distance_km", "rms_accel_mps2"))
    for axis, (a, b) in zip(axes, pairs):
        axis.scatter(real[a], real[b], s=14, color=NEUTRAL, label="logged trips")
        axis.scatter(generated[a], generated[b], s=40, color=HYBRID, marker="D", edgecolor="white",
                     label="generated rare scenarios")
        axis.set_xlabel(a)
        axis.set_ylabel(b)
    axes[0].legend()
    figure.suptitle("Rare scenarios sit where the logs are thin", x=0.01, ha="left", fontweight="bold")
    figure.tight_layout()
    return _save(figure, out, "rare_scenarios.png")


def thermal(pipe, out):
    series = pipe.data.get("thermal")
    if not series:
        return None
    nodes = list(series)
    trip = max(series["stator"], key=lambda k: series["stator"][k][0].max() - series["stator"][k][0].min()
               if len(series["stator"][k][0]) > 900 else 0)
    figure, axes = plt.subplots(len(nodes) + 1, 1, figsize=(10, 2.2 * (len(nodes) + 1)), sharex=True)
    minutes = np.arange(len(series["stator"][trip][0])) / 60
    axes[0].plot(minutes, series["stator"][trip][3] / 1000, color=INK)
    axes[0].set_title(f"Estimated motor heat (kW), held-out trip {trip}")
    for axis, node in zip(axes[1:], nodes):
        truth, model, coolant, _ = series[node][trip]
        axis.plot(minutes, truth, color=INK, label="measured")
        axis.plot(minutes, model, color=HYBRID, label="thermal model")
        axis.plot(minutes, coolant, color=THIRD, lw=0.9, label="coolant (input)")
        rmse = float(np.sqrt(np.mean((model - truth) ** 2)))
        axis.set_title(f"{node} temperature (°C), RMSE on this trip {rmse:.1f} °C")
    axes[1].legend(ncol=3)
    axes[-1].set_xlabel("minutes")
    figure.tight_layout()
    return _save(figure, out, "thermal.png")


def make_all(pipe, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    makers = (telemetry, ladder, parity, by_temperature, parameters, correlation, lag_curve,
              sensor_noise, fix_check, rare, thermal)
    with plt.rc_context():
        plt.style.use("default")  # other packages (FASTSim) change the global style on import
        plt.rcParams.update(STYLE)
        return [path for path in (maker(pipe, directory) for maker in makers) if path]

"""A self-contained HTML report of one pipeline run."""
from __future__ import annotations

import base64
import html
from pathlib import Path

STYLE = """
body{font:14px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif;color:#191919;max-width:1080px;margin:32px auto;padding:0 20px}
h1{margin-bottom:0}h2{margin-top:36px;border-bottom:1px solid #e7e7e7;padding-bottom:4px}
table{border-collapse:collapse;margin:8px 0;font-variant-numeric:tabular-nums}
td,th{border:1px solid #e7e7e7;padding:4px 10px;text-align:left}th{background:#f9f9f9}
img{max-width:100%;margin:8px 0}.PASS{color:#006c10}.WARN{color:#8a5b00}.FAIL{color:#b3261e}
.muted{color:#666}
"""


def _cell(value):
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.4g}"
    return html.escape(str(value))


def _table(rows, columns=None):
    if not rows:
        return "<p class='muted'>nothing to show</p>"
    columns = columns or list(rows[0])
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in columns)
    body = "".join("<tr>" + "".join(f"<td>{_cell(r.get(c, ''))}</td>" for c in columns) + "</tr>" for r in rows)
    return f"<table><tr>{head}</tr>{body}</table>"


def write(results, out_dir):
    out_dir = Path(out_dir)
    parts = [f"<!doctype html><meta charset='utf-8'><title>Sim-to-real report</title><style>{STYLE}</style>",
             "<h1>Sim-to-real calibration report</h1>",
             f"<p class='muted'>run {results['created']}, registry version {results.get('registry_version')}</p>"]
    data = results["data"]
    parts.append(f"<p>{data['trips']} trips, {data['hours']:.0f} h, {data['km']:.0f} km, vehicles "
                 f"{', '.join(data['vehicles'])}; split by time: {data['split']}</p>")

    gates = results["verification"]["gates"]
    passed = sum(g["passed"] for g in gates)
    parts.append(f"<h2>Acceptance gates: {passed} of {len(gates)} passed</h2>")
    parts.append(_table([{"metric": g["metric"], "value": g["value"], "limit": g["limit"],
                          "result": "PASS" if g["passed"] else "FAIL"} for g in gates]))

    if results["verification"].get("gains"):
        parts.append("<h2>Is each improvement real? 95 % bootstrap intervals over test trips</h2>")

        def interval(g):
            verdict = "" if g["low"] > 0 or g["high"] < 0 else ", not separable from zero"
            return f"{g['gain']:+.2f} [{g['low']:+.2f}, {g['high']:+.2f}]{verdict}"

        parts.append(_table([{"model": g["model"], "compared with": g["over"],
                              "energy error gain (points)": interval(g["energy_error_median_pct"]),
                              "power RMSE gain (kW)": interval(g["power_rmse_kw"])}
                             for g in results["verification"]["gains"]]))

    if results["verification"].get("parameter_gates"):
        promoted = "promoted" if results.get("registry_promoted") else "recorded, not promoted"
        parts.append(f"<h2>Calibrated parameters on their own (registry): {promoted}</h2>")
        parts.append(_table([{"metric": g["metric"], "value": g["value"], "limit": g["limit"],
                              "result": "PASS" if g["passed"] else "FAIL"}
                             for g in results["verification"]["parameter_gates"]]))

    parts.append(f"<h2>Pre-flight checks: {results['preflight']['verdict']}</h2><table>")
    parts += [f"<tr><td class='{c['status']}'><b>{c['status']}</b></td><td>{html.escape(c['name'])}</td>"
              f"<td>{html.escape(c['detail'])}</td></tr>" for c in results["preflight"]["checks"]]
    parts.append("</table>")

    parts.append("<h2>Calibrated parameters</h2>")
    parts.append(_table(results["calibration"]["parameters"]))
    parts.append("<h2>Held-out test trips</h2>")
    parts.append(_table([{"model": name, **values} for name, values in results["verification"]["test_set"].items()],
                        ["model", "energy_error_median_pct", "energy_bias_pct", "total_energy_error_pct",
                         "power_rmse_kw", "power_r2", "soc_end_mae_pts", "voltage_rmse_v"]))
    for key, title in (("uncertainty", "Prediction-interval coverage"), ("tracking", "Trip-by-trip adaptation"),
                       ("closed_loop", "Closed loop with the controller"), ("rare_scenarios", "Rare scenarios"),
                       ("fix_verification", "Fix and re-verify")):
        if results.get(key):
            parts.append(f"<h2>{title}</h2>")
            parts.append(_table([{k: v for k, v in results[key].items() if k != "final"}]))
    if results.get("falsification"):
        parts.append("<h2>Requirement falsification</h2>")
        parts.append(_table(results["falsification"],
                            ["requirement", "limit", "worst_value", "unit", "violated", "evaluations"]))
    if results.get("surrogate"):
        s = results["surrogate"]
        parts.append(f"<h2>Surrogate</h2><p>{html.escape(s['model'])}, {s['training_runs']} training runs; "
                     f"{s['speedup']:.0f}x faster than the full simulation.</p>")
        parts.append(_table([{"output": k, "r2": s["r2"][k], "mean absolute error": s["mae"][k]} for k in s["r2"]]))
        parts.append(_table(s["confirmed"]))
    if results.get("thermal"):
        parts.append("<h2>Thermal model (held-out trips)</h2>")
        parts.append(_table([{"node": node, "tau_s": v["tau_s"], "tau at limit": v["tau_at_bound"],
                              "model RMSE C": v["rmse_c"]["model"],
                              "hold first value C": v["rmse_c"]["hold first value"],
                              "equal to coolant C": v["rmse_c"]["equal to coolant"],
                              "peak MAE C": v["peak_error_mae_c"]}
                             for node, v in results["thermal"]["nodes"].items()]))
    if results.get("cross_vehicle"):
        c = results["cross_vehicle"]
        parts.append(f"<h2>Tuned on car {c['tuned_on']}, tested on car {c['tested_on']}</h2>")
        parts.append(_table([{"model": name, **c[name]} for name in ("untuned", "tuned")],
                            ["model", "energy_error_median_pct", "total_energy_error_pct", "power_rmse_kw"]))
    if results.get("sensor_noise"):
        parts.append("<h2>Sensor noise: real against synthetic</h2>")
        parts.append(_table([{"channel": name, "real std": v["real"]["std"], "synthetic std": v["synthetic"]["std"],
                              "real lag-1": v["real"]["lag1"], "synthetic lag-1": v["synthetic"]["lag1"]}
                             for name, v in results["sensor_noise"].items()]))
    parts.append("<h2>Figures</h2>")
    for name in results.get("figures", []):
        encoded = base64.b64encode((out_dir / "figures" / name).read_bytes()).decode()
        parts.append(f"<img alt='{name}' src='data:image/png;base64,{encoded}'>")
    path = out_dir / "report.html"
    path.write_text("\n".join(parts), encoding="utf-8")
    return path

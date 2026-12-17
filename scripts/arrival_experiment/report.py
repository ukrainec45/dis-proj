"""Create the arrival table and three figures from saved runs."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest

from scripts.planning_core.simulation import lower_bound
from scripts.route_planning.report import write_table
from scripts.visibility_localization.core import digest, stable_seed

from .planning import METHODS, PREDICTION_COUNT, RADII, THRESHOLD, read_json
from .scene import read_reference


def load_cases(planning):
    return [read_json(planning / "cases" / f"{task}-{method}-{radius}.json")
            for task in ("task1", "task2") for method in METHODS for radius in RADII]


def load_flights(sensor, route_id, task):
    files = sensor / route_id
    runs = []
    for trial in range(1, 101):
        path = files / f"{trial:03}.json"
        if not path.is_file():
            continue
        result = read_json(path)
        if (result["trial"] != trial or result["condition_seed"] != stable_seed(task, trial, "external_conditions")
                or result["status"] not in ("completed", "navigation_lost")):
            raise ValueError(f"Invalid sensor trial {path}")
        terminal = result["terminal_distance_m"]
        if ((terminal is None) != (result["status"] == "navigation_lost")
                or (terminal is not None and (not np.isfinite(terminal) or terminal < 0))):
            raise ValueError(f"Invalid terminal distance in {path}")
        runs.append(result)
    return runs


def stats(predictions, flights, radius):
    row = dict(fit_probability=None, validation_probability=None, sensor_recorded=len(flights),
               sensor_arrivals=None, sensor_probability=None, sensor_ci95_low=None,
               sensor_ci95_high=None, sensor_lower_95_one_sided=None, threshold_confirmed=None,
               fit_minus_sensor_pp=None, validation_minus_sensor_pp=None, unfinished=None,
               deviation_median_m=None, deviation_p95_m=None)
    if predictions:
        for key, values in predictions.items():
            row[f"{key}_probability"] = float(np.mean(values <= radius))
    if flights:
        row["unfinished"] = sum(f["terminal_distance_m"] is None for f in flights)
    if len(flights) == 100:
        arrivals = sum(f["terminal_distance_m"] is not None and f["terminal_distance_m"] <= radius
                       for f in flights)
        interval = binomtest(arrivals, 100).proportion_ci(confidence_level=.95, method="exact")
        bound = lower_bound(arrivals, 100)
        deviations = [flight["maximum_deviation_m"] for flight in flights]
        row.update(sensor_arrivals=arrivals, sensor_probability=arrivals / 100,
                   sensor_ci95_low=interval.low, sensor_ci95_high=interval.high,
                   sensor_lower_95_one_sided=bound, threshold_confirmed=bound >= THRESHOLD,
                   deviation_median_m=float(np.median(deviations)),
                   deviation_p95_m=float(np.quantile(deviations, .95)))
        for key in predictions:
            row[f"{key}_minus_sensor_pp"] = 100 * (row[f"{key}_probability"] - arrivals / 100)
    return row


def reference_extent(reference):
    height, width = reference.dsm.shape
    x, y = reference.pixels_to_enu(np.array([-.5, -.5]))
    dx, dy = reference.resolution
    return x, x+width*dx, y-height*dy, y


def route_figure(reference, cases, routes, tasks, path, *, show_route_ids=False):
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), layout="constrained")
    for (task, row), ax in zip(tasks.items(), axes):
        ax.imshow(reference.bgr[:, :, ::-1], extent=reference_extent(reference))
        start, goal = np.asarray(row["fastest"]["xy"])[[0, -1]]
        ax.scatter(*np.array([start, goal]).T, c=["white", "orange"], edgecolor="black", zorder=5)
        groups = {}
        for case in cases:
            if case["task"] == task and case["route_id"]:
                groups.setdefault(case["route_id"], []).append(f"{case['method']} {case['radius_m']} m")
        for route_id, labels in groups.items():
            if show_route_ids:
                labels = [route_id[:8], *labels]
            ax.plot(*np.asarray(routes[route_id]["xy"]).T, label="\n".join(labels))
        if groups:
            ax.legend(fontsize=8)
        ax.set(title=task, xlabel="East (m)", ylabel="North (m)")
    fig.savefig(path, dpi=170)
    plt.close(fig)


def series_figure(cases, predictions, flights, path):
    unique = {}
    for case in cases:
        if case["route_id"]:
            unique.setdefault(case["route_id"], []).append(case)
    fig, axes = plt.subplots(max(1, (len(unique)+2)//3), 3, squeeze=False,
                             figsize=(13, max(3.3, 3.3*((len(unique)+2)//3))), layout="constrained")
    for ax in axes.flat:
        ax.set_axis_off()
    if not unique:
        axes[0, 1].text(.5, .5, "No selected routes", ha="center")
    for ax, (route_id, group) in zip(axes.flat, unique.items()):
        ax.set_axis_on()
        found = flights[route_id]
        observed = [f["terminal_distance_m"] for f in found if f["terminal_distance_m"] is not None]
        sets = {"fit": predictions[route_id]["fit"], "validation": predictions[route_id]["validation"],
                "sensor": observed}
        for name, data in sets.items():
            if len(data):
                denominator = len(data) if name != "sensor" else len(found)
                ax.step(np.r_[0., np.sort(data)], np.arange(len(data)+1)/denominator, where="post", label=name)
        for radius in RADII:
            ax.axvline(radius, linestyle=":", color="black", alpha=.55)
        task = group[0]["task"]
        ax.set(title=f"{task} · {route_id[:8]} · unfinished {len(found)-len(observed)}/{len(found)}",
               ylabel="Cumulative fraction", xlabel="Terminal distance (m)", ylim=(0, 1.02))
        ax.legend(fontsize=8)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def deviation_figure(cases, summaries, path):
    selected = {case["route_id"]: case for case in cases if case["route_id"]}
    series = [(f"{case['task']} · {route_id[:8]}", summaries[route_id]["deviation_median_m"],
               summaries[route_id]["deviation_p95_m"]) for route_id, case in selected.items()
              if summaries[route_id]["deviation_p95_m"] is not None]
    fig, ax = plt.subplots(figsize=(10, max(3.5, len(series)*.36)), layout="constrained")
    if series:
        labels, median, upper = zip(*series)
        y = np.arange(len(labels))
        ax.hlines(y, median, upper, color="0.5")
        ax.scatter(median, y, label="Median")
        ax.scatter(upper, y, label="95th percentile")
        ax.set_yticks(y, labels)
        ax.legend()
    else:
        ax.text(.5, .5, "No complete sensor series", ha="center", transform=ax.transAxes)
        ax.set_yticks([])
    ax.set_xlabel("Maximum lateral deviation during a flight (m)")
    fig.savefig(path, dpi=170)
    plt.close(fig)


def report(reference_path, planning, sensor, output):
    reference, _ = read_reference(reference_path)
    task_set = read_json(planning / "planning.json")["task_set"]
    if task_set["reference"] != reference.identity:
        raise ValueError("Reference changed since planning")
    cases = load_cases(planning)
    ids = {case["route_id"] for case in cases if case["route_id"]}
    routes, predictions, flights = {}, {}, {}
    if (sensor / "sensor.json").is_file():
        metadata = read_json(sensor / "sensor.json")
        if metadata["pilot"] or metadata["route_ids"] != sorted(ids) or metadata["reference"] != reference.identity:
            raise ValueError("Sensor records belong to a different campaign")
    for route_id in sorted(ids):
        path = planning / "routes" / f"{route_id}.json"
        route = read_json(path)
        if digest(route) != route_id:
            raise ValueError(f"Route identity changed: {path}")
        routes[route_id] = route
        with np.load(path.with_suffix(".npz"), allow_pickle=False) as data:
            predictions[route_id] = {key: data[key] for key in ("fit", "validation")}
        for values in predictions[route_id].values():
            if values.shape != (PREDICTION_COUNT,) or not np.isfinite(values).all() or np.any(values < 0):
                raise ValueError(f"Invalid prediction samples for {route_id}")
        flights[route_id] = load_flights(sensor, route_id, route["task"])
    baseline = {(c["task"], c["radius_m"]): c.get("route_time_s") for c in cases if c["method"] == "time_only_astar"}
    rows, summaries = [], {}
    for case in cases:
        route_id, radius = case["route_id"], case["radius_m"]
        summary = stats(predictions.get(route_id, {}), flights.get(route_id, []), radius)
        case_time = case.get("route_time_s")
        fastest = baseline[case["task"], radius]
        rows.append(dict(task=case["task"], method=case["method"], radius_m=radius,
                         status=case["status"], route_id=route_id, search_seconds=case["search_seconds"],
                         route_time_s=case_time, extra_time_s=case_time-fastest if None not in (case_time, fastest) else None,
                         **summary))
        summaries[route_id] = summary
    output.mkdir(parents=True, exist_ok=True)
    write_table(output / "arrival.csv", rows)
    route_figure(reference, cases, routes, task_set["tasks"], output / "routes.png")
    series_figure(cases, predictions, flights, output / "terminal_distance.png")
    deviation_figure(cases, summaries, output / "deviation.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "planning", "sensor", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    report(args.reference, args.planning, args.sensor, args.output)


if __name__ == "__main__":
    main()

"""Save Colab previews from the arrival reference, frozen plans and sensor records."""

import argparse
from pathlib import Path

import numpy as np

from scripts.visibility_localization.core import digest

from .planning import RADII, read_json
from .report import load_cases, plt, reference_extent, route_figure
from .scene import read_reference
from .sensor import pilot_route


def map_preview(reference, output):
    extent = reference_extent(reference)
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), layout="constrained")
    axes[0].imshow(reference.bgr[:, :, ::-1], extent=extent)
    height = axes[1].imshow(reference.dsm, extent=extent, cmap="terrain")
    axes[0].set_title("Еталонна RGB-карта")
    axes[1].set_title("Карта висот видимої поверхні")
    fig.colorbar(height, ax=axes[1], shrink=.75, label="Висота, м")
    for ax in axes:
        ax.set(xlabel="Схід, м", ylabel="Північ, м")
    fig.savefig(output / "map.png", dpi=150)
    plt.close(fig)


def track_preview(reference, runs, output):
    columns = min(len(runs), 3)
    rows = (len(runs) + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, squeeze=False, figsize=(5.1 * columns, 4.8 * rows),
                             layout="constrained")
    extent = reference_extent(reference)
    for ax in axes.flat:
        ax.set_axis_off()
    for ax, (label, route, flight) in zip(axes.flat, runs):
        ax.set_axis_on()
        ax.imshow(reference.bgr[:, :, ::-1], extent=extent)
        planned = np.asarray(route["xy"])
        path = np.asarray(flight["track_xyz_m"])[:, :2]
        ax.plot(*planned.T, "--", color="#f5f768", linewidth=2.4, label="Заплановано")
        ax.plot(*path.T, color="#40e0ff", linewidth=1.6, label="Фактично")
        ax.scatter(*planned[0], color="white", edgecolor="black", zorder=5, label="Старт")
        ax.scatter(*planned[-1], color="#f5f768", edgecolor="black", zorder=5, marker="*", s=110, label="Ціль")
        ax.scatter(*path[-1], color="#40e0ff", edgecolor="black", zorder=5, marker="X", label="Кінець польоту")
        for radius in RADII:
            ax.add_patch(plt.Circle(planned[-1], radius, fill=False, linestyle=":", color="white", alpha=.8))
        distance = flight["terminal_distance_m"]
        status = f"Похибка {distance:.2f} м" if distance is not None else "Навігацію втрачено"
        ax.set(title=f"{label} · №{flight['trial']:03d}\n{status}", xlabel="Схід, м", ylabel="Північ, м")
        ax.legend(loc="best", fontsize=8)
    fig.savefig(output, dpi=150)
    plt.close(fig)


def preview(reference_path, output, *, planning=None, sensor=None, pilot=None, trial=None):
    reference, _ = read_reference(reference_path)
    output.mkdir(parents=True, exist_ok=True)
    map_preview(reference, output)
    if pilot is not None and (pilot / "sensor.json").is_file():
        manifest = read_json(pilot / "sensor.json")
        route, _ = pilot_route(reference, open_endpoints=manifest.get("open_endpoints", False))
        route_id = digest(route)
        if manifest["reference"] != reference.identity or manifest["route_ids"] != [route_id]:
            raise ValueError("Pilot records belong to a different reference or route")
        flight = pilot / route_id / "001.json"
        if flight.is_file():
            track_preview(reference, [("Пілот", route, read_json(flight))], output / "pilot.png")
    if planning is None:
        return
    task_set = read_json(planning / "planning.json")["task_set"]
    if task_set["reference"] != reference.identity:
        raise ValueError("Planning records belong to a different reference")
    cases = load_cases(planning)
    ids = sorted({case["route_id"] for case in cases if case["route_id"]})
    routes = {route_id: read_json(planning / "routes" / f"{route_id}.json") for route_id in ids}
    if any(digest(route) != route_id for route_id, route in routes.items()):
        raise ValueError("A planned route has changed")
    route_figure(reference, cases, routes, task_set["tasks"], output / "planned.png", show_route_ids=True)
    if sensor is None or not (sensor / "sensor.json").is_file():
        return
    manifest = read_json(sensor / "sensor.json")
    if manifest["reference"] != reference.identity or manifest["route_ids"] != ids or manifest["pilot"]:
        raise ValueError("Sensor records belong to a different campaign")
    runs = []
    for route_id, route in routes.items():
        candidates = sorted((sensor / route_id).glob("[0-9][0-9][0-9].json"))
        if trial is not None:
            candidates = [path for path in candidates if int(path.stem) == trial]
        if candidates:
            label = f"{route['task']} · {route_id[:8]}"
            runs.append((label, route, read_json(candidates[-1])))
    if runs:
        track_preview(reference, runs, output / "actual.png")
    else:
        (output / "actual.png").unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--planning", type=Path)
    parser.add_argument("--sensor", type=Path)
    parser.add_argument("--pilot", type=Path)
    parser.add_argument("--trial", type=int, choices=range(1, 101), metavar="1..100")
    args = parser.parse_args()
    preview(args.reference, args.output, planning=args.planning, sensor=args.sensor,
            pilot=args.pilot, trial=args.trial)


if __name__ == "__main__":
    main()


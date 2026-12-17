"""Tabular results and geometry of independently simulated tracks."""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle
import numpy as np
from shapely import LineString, distance, get_parts, linestrings, points, prepare


def corridor_measurements(graph, route, trace, half_width):
    if not trace:
        raise ValueError("a route trace is required for corridor measurements")
    path = graph.points(route)
    if len(path) == 1:
        return np.zeros(len(trace[0])), np.zeros(len(trace[0]), dtype=bool)
    line = LineString(path)
    corridor = line.buffer(half_width)
    prepare(corridor)
    tracks = np.stack(trace, axis=1)
    moving = np.any(tracks != tracks[:, :1], axis=(1, 2))
    outside = ~corridor.covers(points(tracks[:, 0]))
    outside[moving] = ~corridor.covers(linestrings(tracks[moving]))
    return np.max([distance(points(sample), line) for sample in trace], axis=0), outside


def write_table(path, rows):
    if rows:
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)


def write_map(path, scene, graph, selected, half_width, *, diagnostic=None, method_names=None,
              origins=None):
    methods = {
        "astar_post": "A* · complete-route scoring",
        "astar_incremental": "A* · scoring during search",
        "emoa_post": "EMOA* · complete-route scoring",
    }
    titles = {"time_only_astar": "A* · flight time only", **methods}
    methods = {name: titles[name] for name in (method_names or methods)}
    fig, panels = plt.subplots(1, len(methods), figsize=(4.3 * len(methods), 5),
                               sharex=True, sharey=True, squeeze=False)
    axes = panels[0]
    xmin, xmax, ymin, ymax = scene["extent"]
    mask = np.where(scene["occupancy"], 2, (scene["base_visibility"] < 1).astype(int))
    colours = matplotlib.colors.ListedColormap(["#fafaf8", "#c7d2dd", "#746b68"])
    figure_points = [np.asarray([graph.start_xy, graph.goal_xy])]
    for ax, (method, title) in zip(axes, methods.items()):
        origin = (origins or {}).get(method)
        ax.imshow(mask, extent=(xmin, xmax, ymin, ymax), cmap=colours, vmin=0, vmax=2)
        ax.add_patch(Circle(graph.goal_xy, graph.radius, facecolor="#b8dfae", edgecolor="#377c46"))
        ax.scatter(*graph.start_xy, c="#242424", s=18, zorder=5)
        ax.set_title(title)
        route_data = selected.get(method, diagnostic)
        if route_data is not None:
            route, trace, exits = route_data
            nominal = graph.points(route)
            figure_points.append(nominal)
            if len(nominal) > 1:
                corridor = LineString(nominal).buffer(half_width)
                for polygon in get_parts(corridor):
                    ax.fill(*polygon.exterior.xy, color="#9ad6d6", alpha=.36)
                stack = np.stack(trace, axis=1)
                within = np.flatnonzero(~exits)
                outside = np.flatnonzero(exits)
                if len(outside):
                    ax.add_collection(LineCollection(stack[outside[:12]], colors="#bf483a",
                                                     linewidths=.65, alpha=.55))
                if len(within):
                    ax.add_collection(LineCollection(stack[within[:12]], colors="#238a8a",
                                                     linewidths=.65, alpha=.42))
                shown = np.r_[outside[:12], within[:12]]
                if len(shown):
                    figure_points.append(stack[shown].reshape(-1, 2))
                ax.plot(*nominal.T, c="#143448", lw=1.6, linestyle=(
                    "--" if method not in selected or origin == "diagnostic_fastest" else "-"))
        if origin in ("best_candidate", "diagnostic_fastest"):
            text = {"best_candidate": "Best evaluated candidate",
                    "diagnostic_fastest": "Diagnostic fastest path"}[origin]
            ax.text(.5, .06, text, transform=ax.transAxes, ha="center", fontsize=8,
                    bbox={"facecolor": "white", "edgecolor": "none", "alpha": .85})
        elif method not in selected:
            text = "No eligible route found"
            if diagnostic is not None:
                text += "\nFastest path shown for reference"
            ax.text(.5, .06, text, transform=ax.transAxes, ha="center", fontsize=8,
                    bbox={"facecolor": "white", "edgecolor": "none", "alpha": .85})
        ax.set_aspect("equal")
        ax.ticklabel_format(useOffset=True, style="plain")
        ax.set_xlabel("Easting (m)")
    axes[0].set_ylabel("Northing (m)")
    bounds = np.concatenate(figure_points)
    margin = graph.radius + half_width
    if graph.finish_at_center:
        axes[0].set_xlim(xmin, xmax)
        axes[0].set_ylim(ymin, ymax)
    else:
        axes[0].set_xlim(bounds[:, 0].min() - margin, bounds[:, 0].max() + margin)
        axes[0].set_ylim(bounds[:, 1].min() - margin, bounds[:, 1].max() + margin)
    fig.text(.5, .03, "Dark: nominal route · green: delivery zone · blue fill: corridor · "
                      "grey: poor visibility / obstacles · red tracks: corridor exceeded", ha="center")
    fig.tight_layout(rect=(0, .06, 1, 1))
    fig.savefig(path, dpi=140)
    plt.close(fig)

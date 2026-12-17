"""Freeze task profiles and run the sixteen arrival planning cases."""

import argparse
from functools import partial
import json
from pathlib import Path
from time import monotonic

from affine import Affine
import numpy as np
from scipy.ndimage import minimum_filter

from scripts.correction_models.raster import WindowReference, bounded_window, geometry_bounds
from scripts.pipeline.nav_quality import compute_rgb_localization_metric
from scripts.pipeline.utils.grid import NEIGHBOR_OFFSETS
from scripts.planning_core.graph import Edge, GOAL, Graph
from scripts.planning_core.search import astar, emoa_post, time_only_astar
from scripts.planning_core.simulation import ARRIVED, Simulator, load_drift, lower_bound
from scripts.planning_core.vml import ForestCorrection
from scripts.visibility_localization.core import digest, file_hash, stable_seed

from .scene import GAZEBO_SCENES, SENSOR_CAMERA_TO_ENU, read_reference


METHODS = {"time_only_astar": time_only_astar, "astar_post": partial(astar, incremental=False),
           "astar_incremental": partial(astar, incremental=True), "emoa_post": emoa_post}
RADII = (5, 10)
PERIOD = 10
SEARCH_COUNT = 512
PREDICTION_COUNT = 4096
SEARCH_SECONDS = 300
THRESHOLD = .90
SPEED = 2.5
SIGMA_FLOOR = 5.
ENDPOINT_RADIUS_M = 6.
ENDPOINT_MAX_RELIEF_M = 1.5
ENDPOINT_GROUND_TOLERANCE_M = 2.5


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path, value):
    partial_path = path.with_suffix(".partial")
    partial_path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    partial_path.replace(path)


class LocalCorrectionMap:
    """Geometry-only forest model reference without a geographic projection."""

    crs = "LOCAL_ENU"

    def __init__(self, reference):
        self.reference = self
        self.data = reference
        self.mask = np.isfinite(reference.dsm)
        self.map_id = digest(reference.identity)
        x, neg_y = reference.origin - reference.resolution / 2
        dx, dy = reference.resolution
        self.transform = Affine(dx, 0, x, 0, -dy, -neg_y)

    def outside_smoke(self, xy):
        return True

    def geometry_window(self, query):
        return self._window(query, geometry_only=True)

    def window(self, query):
        return self._window(query, geometry_only=False)

    def _window(self, query, *, geometry_only):
        from rasterio.windows import transform

        height, valid = self.data.heights(query.position[None, :2])
        if not valid[0]:
            raise ValueError("no_map_coverage")
        z = float(height[0])
        window = bounded_window(geometry_bounds(query, z), self.transform, *self.mask.shape[::-1])
        resolution = self.data.resolution
        slices = window.toslices()
        image = None if geometry_only else self.data.bgr[slices]
        return WindowReference(image, self.mask[slices], transform(window, self.transform),
                               self.crs, resolution, resolution, z)


class SceneGrid:
    def __init__(self, reference):
        self.ref = reference
        self.side = max(4, round(6 / reference.resolution[0]))
        self.stride = reference.resolution * self.side
        rows, cols = np.asarray(reference.dsm.shape) // self.side
        if min(rows, cols) < 8:
            raise ValueError("The reference is too small for task selection")
        rgb = reference.bgr[:rows*self.side, :cols*self.side, ::-1]
        patches = rgb.reshape(rows, self.side, cols, self.side, 3).swapaxes(1, 2)
        self.quality, self.corners, self.texture = compute_rgb_localization_metric(patches)
        mask = np.isfinite(reference.dsm[:rows*self.side, :cols*self.side])
        coverage = mask.reshape(rows, self.side, cols, self.side).mean(axis=(1, 3))
        centers = int(np.rint((self.side - 1) / 2))
        self.covered = (coverage >= .9) & mask[centers::self.side, centers::self.side]
        self.altitude = float(np.nanmax(reference.dsm) + 32)

    def xy(self, cell):
        return tuple(self.ref.pixels_to_enu(np.asarray(cell) * self.side + (self.side - 1) / 2))

    def open_endpoints(self):
        """Find flat patches near surrounding ground level in the surface model."""
        dsm = np.asarray(self.ref.dsm)
        rows, cols = self.covered.shape
        blocks = dsm[:rows*self.side, :cols*self.side].reshape(rows, self.side, cols, self.side)
        lows = np.where(np.isfinite(blocks), blocks, np.inf).min(axis=(1, 3))
        ground = minimum_filter(lows, size=9, mode="nearest")
        rx, ry = np.ceil(ENDPOINT_RADIUS_M / self.ref.resolution).astype(int)
        yy, xx = np.ogrid[-ry:ry+1, -rx:rx+1]
        dx, dy = self.ref.resolution
        disk = (xx*dx)**2 + (yy*dy)**2 <= ENDPOINT_RADIUS_M**2
        allowed = np.zeros_like(self.covered)
        for y, x in zip(*np.nonzero(self.covered)):
            col, row = np.rint(np.array([x, y]) * self.side + (self.side - 1) / 2).astype(int)
            if not (rx <= col < dsm.shape[1]-rx and ry <= row < dsm.shape[0]-ry):
                continue
            if dsm[row, col] > ground[y, x] + ENDPOINT_GROUND_TOLERANCE_M:
                continue
            patch = dsm[row-ry:row+ry+1, col-rx:col+rx+1][disk]
            valid = patch[np.isfinite(patch)]
            allowed[y, x] = len(valid) >= .95 * len(patch) and np.ptp(valid) <= ENDPOINT_MAX_RELIEF_M
        return allowed

    def graph(self, start, goal, radius, quality_weight=0.):
        rows, cols = self.covered.shape
        if any(not (0 <= x < cols and 0 <= y < rows and self.covered[y, x]) for x, y in (start, goal)):
            raise ValueError("Task endpoints require valid map coverage")
        edges = []
        for y, x in zip(*np.nonzero(self.covered)):
            u = (int(x), int(y))
            if u == goal:
                continue
            for dx, dy in NEIGHBOR_OFFSETS:
                a, b = v = (x + dx, y + dy)
                if not (0 <= a < cols and 0 <= b < rows and self.covered[b, a]
                        and self.covered[y, a] and self.covered[b, x]):
                    continue
                time = float(np.linalg.norm(self.stride * [dx, dy]) / SPEED)
                quality = (self.quality[y, x] + self.quality[b, a]) / 2
                costs = tuple(float(time * (1 - (layer[y, x] + layer[b, a]) / 2))
                              for layer in (self.corners, self.texture))
                edges.append(Edge(len(edges), u, GOAL if v == goal else tuple(map(int, v)),
                                  self.xy(u), self.xy(v), (time * (1 + quality_weight * (1 - quality)), *costs)))
        return Graph(start, self.xy(start), self.xy(goal), radius, edges, finish_at_center=True)


def task_candidates(grid, *, staggered=False, wide=False):
    rows, cols = grid.covered.shape
    if wide:
        for near, far in ((.15, .15), (.1, .2), (.2, .1)):
            left, right = round((cols - 1) * near), round((cols - 1) * (1-far))
            top, bottom = round((rows - 1) * near), round((rows - 1) * (1-far))
            for shift in (0, -1, 1, -2, 2, -3, 3):
                for row in range(3, rows - 3, 2):
                    yield (left, row), (right, row + shift)
                for col in range(3, cols - 3, 2):
                    yield (col, top), (col + shift, bottom)
        return
    left, right = round((cols - 1) * .25), round((cols - 1) * .75)
    top, bottom = round((rows - 1) * .25), round((rows - 1) * .75)
    for row in range(top, bottom + 1, 2):
        yield (left, row), (right, row)
    for col in range(left, right + 1, 2):
        yield (col, top), (col, bottom)
    if staggered:
        # Include short diagonals in this scene, so routes of equal length can
        # pass on different sides of a feature while keeping comparable spans.
        for shift in (-2, -1, 1, 2):
            for row in range(top, bottom + 1, 2):
                yield (left, row), (right, row + shift)
            for col in range(left, right + 1, 2):
                yield (col, top), (col + shift, bottom)


def profile(grid, route, goal):
    cells = [e.source for e in route] + [goal]
    xy = np.asarray([grid.xy(cell) for cell in cells])
    lengths = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    values = np.array([grid.quality[y, x] for x, y in cells])
    return dict(xy=xy.tolist(), quality=values.tolist(), distance_m=np.r_[0, lengths.cumsum()].tolist(),
                time_s=float(lengths.sum() / SPEED), mean_quality=float(np.average((values[1:] + values[:-1])/2,
                                                                                    weights=lengths)))


def freeze_tasks(reference_path, output):
    if output.exists():
        raise FileExistsError(output)
    reference, meta = read_reference(reference_path)
    grid = SceneGrid(reference)
    candidates = []
    gazebo = meta["scene"] in GAZEBO_SCENES
    endpoints = grid.open_endpoints() if gazebo else grid.covered
    for start, goal in task_candidates(grid, staggered=gazebo, wide=gazebo):
        if not all(endpoints[y, x] for x, y in (start, goal)):
            continue
        profiles = []
        for weight in (0., 3.):
            graph = grid.graph(start, goal, 5, weight)
            route = time_only_astar(graph, None, threshold=0, deadline=np.inf).route
            if route is None:
                break
            profiles.append(profile(grid, route, goal))
        if len(profiles) != 2:
            continue
        fastest, alternate = profiles
        if gazebo and fastest["time_s"] < 3 * PERIOD:
            continue
        if (alternate["time_s"] <= 1.6 * fastest["time_s"]
                and alternate["xy"] != fastest["xy"]):
            candidates.append(dict(start=start, goal=goal, fastest=fastest, alternate=alternate,
                                   contrast=alternate["mean_quality"] - fastest["mean_quality"]))
    pairs = [(a, b) for a in candidates for b in candidates
             if abs(a["contrast"]) <= .05 and b["contrast"] >= .10]
    if not pairs:
        geometry = " with flat open endpoints and at least three correction times" if gazebo else ""
        raise ValueError(f"No task pair meets the 0.05/0.10 quality-contrast cutoffs{geometry} in this crop")
    a, b = min(pairs, key=lambda p: (abs(p[0]["fastest"]["time_s"] - p[1]["fastest"]["time_s"]),
                                     -p[1]["contrast"], abs(p[0]["contrast"])))
    tasks = {"task1": a, "task2": b}
    output.parent.mkdir(parents=True, exist_ok=True)
    save_json(output, dict(reference=reference.identity, altitude_m=grid.altitude, speed_mps=SPEED,
                           scene=meta["scene"], tasks=tasks, candidates=candidates))
    write_profiles(output.with_suffix(".png"), grid, tasks)


def write_profiles(path, grid, tasks):
    from .report import plt

    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    for (task, row), (map_ax, profile_ax) in zip(tasks.items(), axes):
        map_ax.imshow(grid.quality, extent=grid_extent(grid), vmin=0, vmax=1, cmap="viridis")
        for name in ("fastest", "alternate"):
            data = row[name]
            map_ax.plot(*np.asarray(data["xy"]).T, label=name)
            profile_ax.plot(data["distance_m"], data["quality"], label=name)
        map_ax.set(title=task, xlabel="East (m)", ylabel="North (m)")
        profile_ax.set(title=f"{task} · contrast {row['contrast']:+.3f}", xlabel="Distance (m)",
                       ylabel="Navigation quality", ylim=(0, 1))
        profile_ax.legend()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def grid_extent(grid):
    rows, cols = grid.covered.shape
    x, y = grid.xy((0, 0))
    dx, dy = grid.stride
    return (x-dx/2, x+(cols-.5)*dx, y-(rows-.5)*dy, y+dy/2)


def run_planning(reference_path, task_path, segments, frozen, model, output):
    reference, meta = read_reference(reference_path)
    grid = SceneGrid(reference)
    task_set = read_json(task_path)
    if task_set["reference"] != reference.identity or grid.altitude != task_set["altitude_m"]:
        raise ValueError("Frozen tasks do not match the reference")
    camera = (tuple(meta["image_shape"]), np.asarray(meta["K"]), SENSOR_CAMERA_TO_ENU)
    correction = ForestCorrection(LocalCorrectionMap(reference), frozen, model, grid.altitude,
                                  camera=camera, absolute_altitude=True, sigma_floor=SIGMA_FLOOR)
    drift = load_drift(segments)
    manifest = dict(task_set=task_set, scene=meta, model=correction.model_id, bell412=file_hash(segments),
                    search_seconds=SEARCH_SECONDS, search_count=SEARCH_COUNT, prediction_count=PREDICTION_COUNT,
                    threshold=THRESHOLD, period_s=PERIOD, sigma_floor_m=SIGMA_FLOOR)
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "planning.json"
    if manifest_path.exists() and read_json(manifest_path) != manifest:
        raise ValueError("Planning inputs changed. Use a new output directory.")
    save_json(manifest_path, manifest)
    (output / "cases").mkdir(exist_ok=True)
    (output / "routes").mkdir(exist_ok=True)
    for task, endpoints in task_set["tasks"].items():
        for radius in RADII:
            graph = grid.graph(tuple(endpoints["start"]), tuple(endpoints["goal"]), radius)
            for method, solve in METHODS.items():
                path = output / "cases" / f"{task}-{method}-{radius}.json"
                if path.exists():
                    continue
                print(f"{task} / {method} / {radius} m", flush=True)
                planner = Simulator(graph, drift["fit"], correction, count=SEARCH_COUNT,
                                    seed=stable_seed(task, "search"), period=PERIOD)
                correction._lookup.cache_clear()
                started = monotonic()
                result = solve(graph, planner, threshold=THRESHOLD, deadline=started + SEARCH_SECONDS)
                case = dict(task=task, method=method, radius_m=radius, search_seconds=monotonic()-started,
                            status="not_found" if result.completed else "timeout", route_id=None,
                            evaluated_routes=result.evaluations, correction_queries=dict(planner.observed_support))
                if result.route is not None:
                    case.update(select_route(output, task, graph, planner, correction, drift, result))
                save_json(path, case)


def select_route(output, task, graph, planner, correction, drift, result):
    edges = result.route
    policy = {}
    state = planner.evaluate(edges, record_policy=policy)
    arrivals = int(np.count_nonzero(state.status == ARRIVED))
    if result.successes is not None and arrivals != result.successes:
        raise RuntimeError("Search and full route evaluation disagree")
    route = dict(task=task, xy=graph.points(edges).tolist(), durations_s=[e.duration for e in edges],
                 period_s=PERIOD, sigma_by_event_m={str(k): v for k, v in policy.items()})
    route_id = digest(route)
    route_path = output / "routes" / f"{route_id}.json"
    if not route_path.exists():
        route_predictions = {}
        for split, samples in drift.items():
            sim = Simulator(graph, samples, correction, count=PREDICTION_COUNT,
                            seed=stable_seed(task, "prediction", split), period=PERIOD)
            final = sim.evaluate(edges, policy=policy)
            route_predictions[split] = np.linalg.norm(final.actual - graph.goal_xy, axis=1)
        np.savez_compressed(route_path.with_suffix(".npz"), **route_predictions)
        save_json(route_path, route)
    return dict(status="selected" if result.completed else "selected_at_timeout", route_id=route_id,
                route_time_s=sum(route["durations_s"]), search_probability=arrivals / SEARCH_COUNT,
                search_lower_95=lower_bound(arrivals, SEARCH_COUNT),
                correction_opportunities=dict(state.attempts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    freeze = commands.add_parser("freeze")
    for name in ("reference", "output"):
        freeze.add_argument(name, type=Path)
    plan = commands.add_parser("plan")
    for name in ("reference", "tasks", "segments", "frozen", "output"):
        plan.add_argument(name, type=Path)
    plan.add_argument("--model", default="forest_map_no_visibility",
                      choices=("forest_map_no_visibility", "forest_geometry_no_visibility"))
    args = parser.parse_args()
    if args.command == "freeze":
        freeze_tasks(args.reference, args.output)
    else:
        run_planning(args.reference, args.tasks, args.segments, args.frozen, args.model, args.output)


if __name__ == "__main__":
    main()

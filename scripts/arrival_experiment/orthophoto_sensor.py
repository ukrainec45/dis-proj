"""Run closed-loop sensor trials on a route planned from a marked orthophoto."""

import argparse
from math import ceil
from pathlib import Path

from affine import Affine
import cv2
import numpy as np

from scripts.correction_models.environment import verify_cuda_matmul
from scripts.pipeline.chance_constrained.artifacts import load_scene_edges, read_manifest
from scripts.planning_core.graph import GOAL, load_graph
from scripts.route_planning.report import write_table
from scripts.visibility_localization.backend import AnyVisLocBackend, localize
from scripts.visibility_localization.core import defaults, digest, file_hash

from .orthophoto_camera import OrthophotoRenderer, RasterGrid
from .planning import METHODS, read_json, save_json
from .report import load_flights, stats
from .scene import SENSOR_TILT_DEG
from .sensor import CAMERA_HZ, EXTERNAL_CONDITIONS, IMU_HZ, TRIALS, run_trial
from .visualize import plt, track_preview


MODEL = "forest_geometry_no_visibility"


def planned_routes(experiments, split, methods):
    cases, routes = [], {}
    reference = None
    for experiment in experiments:
        scene_path = experiment / "scene/scene_edges.npz"
        scene_manifest = read_manifest(scene_path.with_name("manifest.json"))
        config = read_json(experiment / "planning_config.json")
        source = scene_manifest["source_fingerprints"]
        if reference is not None and source != reference[0]:
            raise ValueError("All planning cases in a sensor campaign must use the same source scene")
        scene = load_scene_edges(scene_path, verify_sources=reference is None)
        sources, crs = scene_manifest["resolved_sources"], str(scene["crs"].item())
        planned_agl = config["altitude"]
        if reference is not None and (crs, planned_agl) != reference[2:]:
            raise ValueError("All planning cases must use the same CRS and planned altitude")
        reference = (source, sources, crs, planned_agl)
        radius = config["arrival_radius_m"]
        if radius in {case["radius_m"] for case in cases}:
            raise ValueError(f"Duplicate planning experiment for {radius} m")
        path = experiment / "planning" / f"full-{split}-{MODEL}" / "routes.json"
        details = read_json(path)["methods"]
        missing = set(methods) - details.keys()
        if missing:
            raise ValueError(f"Planning is incomplete in {path}: {', '.join(sorted(missing))}")
        # Visual quality affects route selection but does not change edge times.
        graph = load_graph(scene_path, np.zeros(scene["grid_shape"]), wind=config["wind"],
                           altitude=planned_agl, airspeed=config["airspeed"],
                           arrival_radius=radius, dem_path=sources["dem"])
        for method in methods:
            selected = details[method]
            edge_ids = selected["route_edge_ids"]
            case = dict(method=method, radius_m=radius, split=split, route_id=None,
                        planning_status="not_found" if selected["search_completed"] else "timeout",
                        predicted_probability=(selected.get("independent") or {}).get("fraction"))
            cases.append(case)
            if not edge_ids:
                continue
            edges = [graph.edges[i] for i in edge_ids]
            xy = graph.points(edges)
            if (edges[0].source != graph.start or edges[-1].target != GOAL
                    or any(a.target != b.source for a, b in zip(edges, edges[1:]))
                    or not np.array_equal(xy, selected["route_xy_m"])):
                raise ValueError(f"The saved {method} route does not agree with its scene graph")
            route = dict(task=experiment.parent.name, xy=xy.tolist(), durations_s=[edge.duration for edge in edges],
                         period_s=config["simulation"]["period"],
                         sigma_by_event_m=selected["planned_sigma_by_event_m"] or {})
            route_id = digest(route)
            routes[route_id] = route
            case.update(route_id=route_id,
                        planning_status="selected" if selected["search_completed"] else "selected_at_timeout")
    return cases, routes, reference


def prepare_camera(sources, crs, xy, *, camera_ortho, map_resolution, camera):
    if not np.isfinite(map_resolution) or map_resolution <= 0:
        raise ValueError("Map resolution must be positive")
    origin = xy[0].copy()
    points = xy - origin
    west, south = points.min(axis=0) - 200
    east, north = points.max(axis=0) + 200
    bounds = (west, south, east, north)
    rgb_grid = RasterGrid.from_bounds(bounds, map_resolution)
    dem_grid = RasterGrid.from_bounds(bounds, 2.)

    def world_grid(grid):
        return RasterGrid(Affine.translation(*origin) * grid.transform, grid.width, grid.height)

    dem = world_grid(dem_grid).read(sources["dem"], crs, elevation=True)
    rgb, coverage = world_grid(rgb_grid).read(sources["rgb_image"], crs)
    camera_rgb, camera_coverage = (world_grid(rgb_grid).read(camera_ortho, crs)
                                   if camera_ortho else (rgb, coverage))
    renderer = OrthophotoRenderer(camera_rgb, camera_coverage, rgb_grid, dem, dem_grid, **camera)
    return renderer, rgb, origin, points


def frame_preview(renderer, pose, output):
    rgb, depth = renderer.capture(pose)
    if not np.isfinite(depth).any():
        raise ValueError("The first camera pose has no intersection with covered orthophoto and DEM")
    path = output / "camera_rgb.png"
    if not cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
        raise OSError(f"Could not save {path}")
    fig, ax = plt.subplots(layout="constrained")
    im = ax.imshow(np.ma.masked_invalid(depth), cmap="viridis")
    fig.colorbar(im, ax=ax, label="Глибина вздовж оптичної осі, м")
    fig.savefig(output / "camera_depth.png", dpi=150)
    plt.close(fig)


def write_sensor_report(output, cases, routes, reference, trials):
    records = {route_id: [flight for flight in load_flights(output / "routes", route_id, route["task"])
                          if flight["trial"] <= trials]
               for route_id, route in routes.items()}
    summary = []
    for case in cases:
        flights = records.get(case["route_id"], [])
        radius = case["radius_m"]
        summary.append(dict(case, trials_requested=trials if case["route_id"] else None,
                            arrivals_observed=sum(f["arrival_by_radius"][str(radius)] for f in flights),
                            **stats({}, flights, radius)))
    save_json(output / "summary.json", summary)
    write_table(output / "summary.csv", summary)
    labels = {}
    for case in cases:
        labels.setdefault(case["route_id"], []).append(f"{case['method']} \u00b7 {case['radius_m']} \u043c")
    runs = [("\n".join(labels[route_id]), routes[route_id], flights[-1])
            for route_id, flights in records.items() if flights]
    if runs:
        track_preview(reference, runs, output / "actual.png")


def sensor_orthophoto(experiment, output, *, split, trials, camera, map_resolution, method=None,
                      additional=(), max_trials=None, camera_ortho=None, vins=None, upstream=None,
                      checkpoint=None, preview_only=False):
    if not 1 <= trials <= TRIALS or (max_trials is not None and max_trials < 1):
        raise ValueError(f"Choose 1 to {TRIALS} trials per route and a positive batch size")
    if not preview_only and any(path is None for path in (vins, upstream, checkpoint)):
        raise ValueError("Sensor execution needs --openvins, --anyvisloc and --checkpoint")
    cases, routes, (sources_hash, sources, crs, planned_agl) = planned_routes(
        (experiment, *additional), split, (method,) if method else METHODS)
    output.mkdir(parents=True, exist_ok=True)
    for case in cases:
        print(f"{case['method']} / {case['radius_m']} m: {case['planning_status']}", flush=True)
    if not routes:
        write_sensor_report(output, cases, routes, None, trials)
        return
    all_points = np.concatenate([route["xy"] for route in routes.values()])
    renderer, rgb, origin, _ = prepare_camera(sources, crs, all_points, camera_ortho=camera_ortho,
                                               map_resolution=map_resolution, camera=camera)
    identity = dict(sources=sources_hash, origin_m=origin.tolist(), map_resolution_m=map_resolution,
                    raster_shape=list(rgb.shape[:2]), map_origin=renderer.rgb_grid.reference_origin.tolist())
    altitudes = {}
    for route_id, route in routes.items():
        points = np.asarray(route["xy"]) - origin
        samples = np.concatenate([np.linspace(a, b, ceil(np.linalg.norm(b-a)/2)+1)
                                  for a, b in zip(points, points[1:])])
        ground = renderer.ground(samples)
        if not np.isfinite(ground).all():
            raise ValueError(f"Route {route_id[:12]} leaves the DEM coverage")
        route["xy"] = points.tolist()
        altitudes[route_id] = float(np.max(ground) + planned_agl)
    reference = renderer.reference(experiment.parent.name, identity, rgb, float(np.nanmedian(renderer.dem)))
    first_id = next(iter(routes))
    first_pose = (*routes[first_id]["xy"][0], altitudes[first_id])
    if preview_only:
        frame_preview(renderer, first_pose, output)
        return
    settings = dict(defaults(), matching_method="Roma", map_alignment="prior_yaw", reference_mode="aerial")
    manifest = dict(reference=identity, cases=cases, altitude_by_route_m=altitudes,
                    camera=camera, K=renderer.K.tolist(), camera_hz=CAMERA_HZ, imu_hz=IMU_HZ,
                    conditions=EXTERNAL_CONDITIONS, camera_source=file_hash(camera_ortho) if camera_ortho else "reference",
                    openvins_runner=file_hash(vins), openvins_library=file_hash(vins.with_name("libov_msckf_lib.so")),
                    camp=file_hash(checkpoint), config=settings, synthetic=True)
    path = output / "sensor.json"
    previous = read_json(path) if path.exists() else None
    if previous and any(previous.get(key) != value for key, value in manifest.items()):
        raise ValueError("Orthophoto sensor inputs changed. Use a different sensor output directory.")
    if not (output / "camera_rgb.png").is_file() or not (output / "camera_depth.png").is_file():
        frame_preview(renderer, first_pose, output)
    jobs = [(route_id, i) for i in range(1, trials+1) for route_id in routes
            if not (output / "routes" / route_id / f"{i:03}.json").exists()]
    print(f"{len(routes)} unique routes, {len(jobs)} trials remaining", flush=True)
    try:
        if jobs:
            verify_cuda_matmul()
            backend = AnyVisLocBackend(upstream, settings, checkpoint)
            manifest["localizer"] = backend.identity
            if previous and previous.get("localizer") != backend.identity:
                raise ValueError("CAMP or RoMa state changed. Use a different sensor output directory.")
            for route_id, route in routes.items():
                directory = output / "routes" / route_id
                directory.mkdir(parents=True, exist_ok=True)
                save_json(directory / "route.json", route)
            save_json(path, manifest)

            def correct(frame, prior, seed):
                return localize(backend, frame, renderer.K, np.zeros(5), reference, prior, "prior", seed)

            for route_id, trial in jobs[:max_trials]:
                result = run_trial(routes[route_id], altitudes[route_id], trial, renderer, vins, correct,
                                   output / "routes" / route_id, depth_limit=np.inf)
                print(f"{route_id[:12]} / {trial:03}: {result['status']} ({result['wall_seconds']:.1f} s)", flush=True)
    finally:
        write_sensor_report(output, cases, routes, reference, trials)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--method", choices=METHODS, help="Run only one method (default: all four)")
    parser.add_argument("--include-experiment", type=Path, action="append", default=[])
    parser.add_argument("--split", choices=("fit", "validation"), default="fit")
    parser.add_argument("--trials", type=int, default=TRIALS)
    parser.add_argument("--max-trials", type=int, help="Limit new flights in this batch")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=960)
    parser.add_argument("--hfov", type=float, default=74.)
    parser.add_argument("--tilt", type=float, default=SENSOR_TILT_DEG)
    parser.add_argument("--map-resolution", type=float, default=.5)
    parser.add_argument("--camera-ortho", type=Path)
    parser.add_argument("--openvins", type=Path)
    parser.add_argument("--anyvisloc", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--preview-only", action="store_true")
    args = parser.parse_args()
    camera = {key: getattr(args, key) for key in ("width", "height", "hfov", "tilt")}
    sensor_orthophoto(args.experiment, args.output, split=args.split, method=args.method, trials=args.trials,
                      camera=camera, map_resolution=args.map_resolution, camera_ortho=args.camera_ortho,
                      vins=args.openvins, upstream=args.anyvisloc, checkpoint=args.checkpoint,
                      preview_only=args.preview_only, additional=args.include_experiment,
                      max_trials=args.max_trials)


if __name__ == "__main__":
    main()


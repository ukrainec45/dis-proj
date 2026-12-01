"""Run the three methods against a shared Pyatka simulator."""
import argparse
from contextlib import contextmanager
from functools import partial
import json
from pathlib import Path
from threading import Event, Thread
from time import monotonic

import numpy as np
import psutil

from scripts.pipeline.chance_constrained.artifacts import (load_scene_edges, read_manifest,
                                                               source_fingerprint)
from scripts.planning_core.graph import GOAL, aligned_quality, load_graph
from scripts.planning_core.search import astar, emoa_post, time_only_astar
from scripts.planning_core.simulation import ARRIVED, Simulator, load_drift, lower_bound
from scripts.planning_core.vml import CorrectionMap, ForestCorrection

from .report import corridor_measurements, write_map, write_table


ROOT = Path(__file__).resolve().parents[2]
METHODS = {
    "astar_post": partial(astar, incremental=False),
    "astar_incremental": partial(astar, incremental=True),
    "emoa_post": emoa_post,
}
AVAILABLE_METHODS = {"time_only_astar": time_only_astar, **METHODS}


@contextmanager
def measure_search():
    process = psutil.Process()
    rss = [process.memory_info().rss]
    stop = Event()

    def sample():
        while not stop.wait(.02):
            rss[0] = max(rss[0], process.memory_info().rss)

    monitor = Thread(target=sample, daemon=True)
    monitor.start()
    try:
        yield rss
    finally:
        rss[0] = max(rss[0], process.memory_info().rss)
        stop.set()
        monitor.join()


def fastest_route(graph):
    node = graph.start
    if node not in graph.remaining_time:
        return None
    route = []
    while node != GOAL:
        edge = min((e for e in graph.outgoing[node] if e.target in graph.remaining_time),
                   key=lambda e: (e.duration + graph.remaining_time[e.target], e.id))
        route.append(edge)
        node = edge.target
    return route


def _estimate(state):
    if state is None:
        return None
    n = len(state.status)
    k = int(np.count_nonzero(state.status == ARRIVED))
    return {"samples": n, "arrivals": k, "fraction": k / n,
            "lower_95": lower_bound(k, n), "corrections": dict(state.attempts)}


def _dump(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def run_experiment(config_path, output, *, only_graphs=None, only_drifts=None, only_models=None,
                   only_methods=None, unlimited=False):
    if output.exists():
        raise FileExistsError(output)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if unlimited:
        config["search_seconds"] = None
    limit = config["search_seconds"]
    methods = only_methods or config.get("methods", METHODS)
    scene_path, segments, frozen_run = (ROOT / config[k] for k in ("scene", "segments", "frozen_run"))
    scene_manifest = scene_path.with_name("manifest.json")
    paths = read_manifest(scene_manifest)["resolved_sources"]
    print("Verifying scene sources and loading the Bell412 drift samples", flush=True)
    scene = load_scene_edges(scene_path, verify_sources=True)
    drift = load_drift(segments)
    if "emoa_post" in methods:
        print("Computing visual navigation quality on the shared grid", flush=True)
        quality = aligned_quality(scene, paths["rgb_image"])
    else:
        # A* uses the same feasible edges and time costs. Its correction
        # simulation reads the reference map, independently of this layer.
        quality = np.zeros(scene["grid_shape"])
    print("Preparing metric reference and VML coverage mask", flush=True)
    correction_map = CorrectionMap(paths["rgb_image"], paths["dem"], paths["visibility_zones"],
                                   str(scene["crs"].item()), mask_pixel_m=float(scene["pixel_size_m"]))
    graph_names = only_graphs or config["graphs"]
    models = only_models or config["models"]
    drifts = only_drifts or drift
    output.mkdir(parents=True, exist_ok=False)
    _dump(output / "manifest.json", {
        "schema": 1,
        "scope": "research_simulation_experimental_vml_transfer",
        "config": config,
        "selection": {"graphs": list(graph_names), "models": list(models), "drifts": list(drifts),
                      "methods": list(methods)},
        "correction_map_id": correction_map.reference.map_id,
        "correction_mask_pixel_size_m": float(scene["pixel_size_m"]),
        "sources": {str(path): source_fingerprint(path) for path in
                    [config_path, scene_path, scene_manifest, segments, frozen_run,
                     *(frozen_run.parent / "models" / f"{name}.json" for name in models)]},
        "scene_sources": read_manifest(scene_manifest)["source_fingerprints"],
    })
    rows = []
    for graph_name in graph_names:
        goal_options = (dict(arrival_radius=config["arrival_radius_m"], dem_path=paths["dem"])
                        if "arrival_radius_m" in config else {})
        graph = load_graph(scene_path, quality, wind=config["wind"], altitude=config["altitude"],
                           airspeed=config["airspeed"], **config["graphs"][graph_name], **goal_options)
        diagnostic_route = fastest_route(graph)
        for name in models:
            correction = ForestCorrection(correction_map, frozen_run, name, config["altitude"])
            for split in drifts:
                case = output / f"{graph_name}-{split}-{name}"
                case.mkdir()
                selected, details = {}, {}
                search_options = dict(count=config["search_count"], seed=config["search_seed"])
                validation_options = dict(count=config["validation_count"], seed=config["validation_seed"])

                def simulator(options):
                    return Simulator(graph, drift[split], correction, **options, **config["simulation"])

                diagnostic_trace = []
                diagnostic_state = (simulator(search_options).evaluate(diagnostic_route, trace=diagnostic_trace)
                                    if diagnostic_route is not None else None)
                diagnostic = _estimate(diagnostic_state)
                diagnostic_map = None
                if diagnostic_route is not None:
                    _, exits = corridor_measurements(graph, diagnostic_route, diagnostic_trace,
                                                     config["corridor_m"])
                    diagnostic_map = (diagnostic_route, diagnostic_trace, exits)
                    diagnostic["route_time_s"] = sum(edge.duration for edge in diagnostic_route)
                    diagnostic["route_edge_ids"] = [edge.id for edge in diagnostic_route]
                    diagnostic["corridor_exit_fraction"] = float(np.mean(exits))
                for method in methods:
                    solve = AVAILABLE_METHODS[method]
                    print(f"{case.name} {method}", flush=True)
                    correction._lookup.cache_clear()
                    planner = simulator(search_options)
                    with measure_search() as rss:
                        started = monotonic()
                        result = solve(graph, planner, threshold=config["threshold"],
                                       deadline=started + limit if limit is not None else np.inf)
                        elapsed = monotonic() - started

                    route = result.route
                    support = dict(planner.observed_support)
                    planning = validation = None
                    policy = None
                    deviations = np.array([])
                    exits = np.array([], dtype=bool)
                    if route is not None:
                        policy = {}
                        planning = _estimate(planner.evaluate(route, record_policy=policy))
                        if result.successes is not None and planning["arrivals"] != result.successes:
                            raise RuntimeError("prefix and full-route simulations disagree")
                        trace = []
                        validation = _estimate(simulator(validation_options).evaluate(
                            route, trace=trace, policy=policy))
                        deviations, exits = corridor_measurements(graph, route, trace, config["corridor_m"])
                        selected[method] = (route, trace, exits)
                    confirmed = (validation["lower_95"] >= config["threshold"]
                                 if validation is not None else None)
                    best = None
                    if result.best_route is not None:
                        if result.best_route == route:
                            best_planning, best_validation = planning, validation
                        else:
                            best_policy = {}
                            best_planning = _estimate(planner.evaluate(
                                result.best_route, record_policy=best_policy))
                            best_validation = _estimate(simulator(validation_options).evaluate(
                                result.best_route, policy=best_policy))
                        if best_planning["arrivals"] != result.best_successes:
                            raise RuntimeError("prefix and full-route simulations disagree for best candidate")
                        best = {
                            "route_edge_ids": [e.id for e in result.best_route],
                            "route_time_s": sum(e.duration for e in result.best_route),
                            "planning": best_planning,
                            "independent": best_validation,
                        }
                    details[method] = {
                        "search_completed": result.completed, "planning": planning,
                        "independent": validation, "confirmed": confirmed,
                        "planned_sigma_by_event_m": policy,
                        "search_correction_support": support,
                        "route_edge_ids": [e.id for e in route] if route is not None else None,
                        "route_xy_m": graph.points(route).tolist() if route is not None else None,
                        "route_time_s": sum(e.duration for e in route) if route is not None else None,
                        "best_evaluated_candidate": best,
                    }
                    row = {
                        "graph": graph_name, "drift_interval": split, "model": name, "method": method,
                        "model_id": correction.model_id,
                        "search_completed": result.completed,
                        "route_time_s": details[method]["route_time_s"],
                        "planning_success": planning["fraction"] if planning else None,
                        "planning_lower_95": planning["lower_95"] if planning else None,
                        "independent_success": validation["fraction"] if validation else None,
                        "independent_lower_95": validation["lower_95"] if validation else None,
                        "confirmed": confirmed,
                        "best_candidate_route_time_s": best["route_time_s"] if best else None,
                        "best_candidate_search_success": best["planning"]["fraction"] if best else None,
                        "best_candidate_independent_success": best["independent"]["fraction"] if best else None,
                        "best_candidate_independent_lower_95": best["independent"]["lower_95"] if best else None,
                        "search_supported_queries": support.get("supported", 0),
                        "search_unsupported_queries": sum(v for k, v in support.items()
                                                          if k.startswith("unsupported:")),
                        "supported_events": validation["corrections"].get("supported", 0) if validation else None,
                        "unsupported_events": validation["corrections"].get("unsupported", 0) if validation else None,
                        "fastest_diagnostic_supported_events": diagnostic["corrections"].get("supported", 0) if diagnostic else None,
                        "fastest_diagnostic_unsupported_events": diagnostic["corrections"].get("unsupported", 0) if diagnostic else None,
                        "fastest_diagnostic_success": diagnostic["fraction"] if diagnostic else None,
                        "fastest_diagnostic_corridor_exit_fraction": diagnostic["corridor_exit_fraction"] if diagnostic else None,
                        "corridor_exit_fraction": float(np.mean(exits)) if len(exits) else None,
                        "sampled_track_deviation_p95_m": float(np.quantile(deviations, .95)) if len(deviations) else None,
                        "sampled_max_track_deviation_m": float(np.max(deviations)) if len(deviations) else None,
                        "search_seconds": elapsed, "peak_rss_mib": rss[0] / 2**20,
                        "expanded": result.expanded, "generated": result.generated,
                        "evaluations": result.evaluations, "risk_pruned": result.pruned,
                    }
                    rows.append(row)
                    _dump(case / "routes.json", {"methods": details, "fastest_route_diagnostic": diagnostic})
                    write_table(output / "summary.csv", rows)
                    print(f"  {row['route_time_s']=}, {confirmed=}, {elapsed=:.2f}s", flush=True)
                write_map(case / "routes.png", scene, graph, selected, config["corridor_m"],
                          diagnostic=diagnostic_map, method_names=methods)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("pyatka.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--graph", action="append", choices=("small", "full"))
    parser.add_argument("--drift", action="append", choices=("fit", "validation"))
    parser.add_argument("--model", action="append",
                        choices=("forest_geometry", "forest_geometry_no_visibility"))
    parser.add_argument("--method", action="append", choices=tuple(AVAILABLE_METHODS))
    parser.add_argument("--unlimited", action="store_true", help="Set no search deadline")
    args = parser.parse_args(argv)
    run_experiment(args.config, args.output, only_graphs=args.graph, only_drifts=args.drift,
                   only_models=args.model, only_methods=args.method, unlimited=args.unlimited)


if __name__ == "__main__":
    main()

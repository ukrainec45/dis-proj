"""Plan the five mapped sites and export a portable Gazebo campaign."""

import argparse
import hashlib
import json
from pathlib import Path
from shutil import copyfile, make_archive
from time import monotonic

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.windows import Window, from_bounds

from scripts.pipeline.chance_constrained.artifacts import load_scene_edges
from scripts.pipeline.chance_constrained.build_inputs import build_inputs
from scripts.planning_core.graph import aligned_quality, load_graph
from scripts.planning_core.simulation import Simulator, load_drift
from scripts.planning_core.vml import CorrectionMap, ForestCorrection
from scripts.route_planning.report import corridor_measurements, write_map, write_table
from scripts.route_planning.run import _estimate, fastest_route, measure_search
from scripts.visibility_localization.core import file_hash

from ..export_colab_folder import INPUTS, MODEL_DIR, ROOT, local_sources
from ..planning import METHODS, read_json, save_json
from .world import export_world


CRS = "EPSG:32635"
MODEL = "forest_geometry_no_visibility"
SITES = {
    "Agro": ("60f93f26bdbb2f00062bcbed_Agro.tif", "aoi_.geojson", "start_goal_.geojson"),
    "Berezivka": ("61178baaac1a340005a1cd3f.tif", "aoi.geojson", "start_goal_points.geojson"),
    "Pulyny": ("608446069f2d7a0007e9b9d6.tif", "aoi.geojson", "start_goal_.geojson"),
    "Pyatka": ("60f6a9c042311e0006681a5a_Pyatka.tif", "aoi.geojson", "start_goal_.geojson"),
    "Zhytomyr_suburban_S2": ("**/T35UPR_20260514T090549_TCI_10m.jp2",
                            "aoi/aoi_zht.geojson", "aoi/start_goal.geojson"),
}
SITE_S2 = "Zhytomyr_suburban_S2"
RADIUS, LIMIT, THRESHOLD, CORRIDOR = 5, 300, .90, 50
ALTITUDE, AIRSPEED = 60., 10.
SEARCH_COUNT, VALIDATION_COUNT = 512, 4096
TEMPLATE = ROOT / "configs/chance_constrained/pyatka.example.json"


def find_source(root, pattern):
    matches = sorted(path for path in root.glob(pattern) if path.is_file())
    if len(matches) != 1:
        raise ValueError(f"Expected one source matching {pattern} under {root}, found {len(matches)}")
    return matches[0]


def site_sources(root, site, spec):
    image, aoi, mission = spec
    markup = ROOT / "path_planning/pre_fligth" / site
    dem = ("pre_flight_planning/Pyatka/dem.tif" if site == "Pyatka"
           else "20260611_33497573_PW5oPDvX/dem.tif")
    nfz = markup / ("nfz/no_fly_zone.geojson" if site == SITE_S2 else "no_fly_zone.geojson")
    visibility = markup / "low_visibility.geojson"
    return dict(rgb_image=find_source(root, image), dem=find_source(root, dem),
                aoi=markup / aoi, mission_points=markup / mission,
                nfz=nfz if nfz.is_file() else None,
                visibility_zones=visibility if visibility.is_file() else None)


def crop_raster(path, destination, area):
    with rasterio.open(path) as source:
        bounds = area.to_crs(source.crs).total_bounds
        window = from_bounds(*bounds, transform=source.transform)
        left, top = np.floor([window.col_off, window.row_off]).astype(int)
        right, bottom = np.ceil([window.col_off + window.width, window.row_off + window.height]).astype(int)
        clipped = Window(left, top, right-left, bottom-top).intersection(
            Window(0, 0, source.width, source.height))
        bands = (1, 2, 3) if source.count >= 3 else (1,)
        temporary = destination.with_suffix(".partial.tif")
        with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True), rasterio.open(
            temporary, "w", driver="GTiff", width=int(clipped.width), height=int(clipped.height),
            count=len(bands), dtype=source.dtypes[0], crs=source.crs,
            transform=source.window_transform(clipped), nodata=source.nodata,
            compress="deflate", tiled=True, BIGTIFF="IF_SAFER",
        ) as target:
            target.colorinterp = tuple(source.colorinterp[index - 1] for index in bands)
            for _, tile in target.block_windows(1):
                src_tile = Window(clipped.col_off + tile.col_off, clipped.row_off + tile.row_off,
                                  tile.width, tile.height)
                target.write(source.read(bands, window=src_tile), window=tile)
                target.write_mask(source.dataset_mask(window=src_tile), window=tile)
    temporary.replace(destination)


def prepare_site(site, sources, directory, scene_dir):
    directory.mkdir(parents=True, exist_ok=True)
    aoi = gpd.read_file(sources["aoi"]).to_crs(CRS)
    padded = aoi.set_geometry(aoi.geometry.envelope.buffer(220, cap_style="square"))
    files = {}
    for key, path in sources.items():
        if path is None:
            files[key] = None
            continue
        destination = directory / (f"{key}.tif" if key in ("dem", "rgb_image") else f"{key}.geojson")
        if (not destination.exists()
                or (key == "mission_points" and destination.read_bytes() != path.read_bytes())):
            if key == "dem" or (key == "rgb_image" and site == SITE_S2):
                crop_raster(path, destination, padded)
            else:
                temporary = destination.with_suffix(".partial")
                copyfile(path, temporary)
                temporary.replace(destination)
        files[key] = destination
    config = read_json(TEMPLATE)
    config["sources"] = {k: p.name if p else None for k, p in files.items()}
    config["grid"]["pixel_size_m"] = 10. if site == SITE_S2 else .5
    config["scenarios"] = config["scenarios"][:1]
    config["operating_points"] = dict(altitudes_agl_m=[ALTITUDE], airspeeds_mps=[AIRSPEED])
    config_path = directory / "scene.json"
    save_json(config_path, config)
    artifact = scene_dir / "scene_edges.npz"
    if not artifact.is_file() or not artifact.with_name("manifest.json").is_file():
        build_inputs(config_path, scene_dir, force=True)
    return aoi.geometry.union_all(), files, artifact


def route_record(graph, route, policy):
    xy = graph.points(route)
    durations = [e.duration for e in route]
    return dict(xy_m=xy.tolist(), durations_s=durations, length_m=float(
                    np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()),
                edge_ids=[edge.id for edge in route], period_s=10,
                sigma_by_event_m={str(k): v for k, v in policy.items()})


def plan_site(site, area, files, artifact, destination, inputs, *,
              seconds=LIMIT, search_count=SEARCH_COUNT, validation_count=VALIDATION_COUNT):
    destination.mkdir(parents=True, exist_ok=True)
    checkpoints = {method: destination / f"{method}.json" for method in METHODS}
    if (destination / "routes.png").is_file() and all(path.is_file() for path in checkpoints.values()):
        return {method: read_json(path) for method, path in checkpoints.items()}
    print(f"{site} / preparing planning graph and RGB coverage", flush=True)
    scene = load_scene_edges(artifact, verify_sources=True)
    quality = aligned_quality(scene, files["rgb_image"])
    correction_map = CorrectionMap(files["rgb_image"], files["dem"], files["visibility_zones"],
                                   CRS, mask_pixel_m=float(scene["pixel_size_m"]))
    reference = correction_map.reference
    graph = load_graph(artifact, quality, wind="nominal", altitude=ALTITUDE, airspeed=AIRSPEED,
                       arrival_radius=RADIUS, dem_path=files["dem"], exact_start=True, area=area,
                       coverage=(reference.mask, reference.mask_transform))
    correction = ForestCorrection(correction_map, inputs / "frozen_run.json", MODEL, ALTITUDE)
    drift = load_drift(inputs / "segments.csv")
    baseline = fastest_route(graph)
    records, overlays = {}, {}
    for method, solve in METHODS.items():
        path = checkpoints[method]
        if path.is_file():
            records[method] = read_json(path)
            continue
        print(f"{site} / {method}", flush=True)
        correction._lookup.cache_clear()
        planner = Simulator(graph, drift["fit"], correction, count=search_count, seed=42)
        with measure_search() as rss:
            started = monotonic()
            outcome = solve(graph, planner, threshold=THRESHOLD, deadline=started + seconds)
            elapsed = monotonic() - started
        route = outcome.route
        origin = "time_only" if method == "time_only_astar" else "accepted"
        if route is None:
            route, origin = outcome.best_route, "best_candidate"
        if route is None:
            route, origin = baseline, "diagnostic_fastest" if baseline is not None else "no_route"
        record = dict(site=site, method=method, origin=origin, search_completed=outcome.completed,
                      search_seconds=elapsed, peak_rss_mib=rss[0] / 2**20,
                      expanded=outcome.expanded, generated=outcome.generated,
                      evaluated=outcome.evaluations, risk_pruned=outcome.pruned,
                      search_support=dict(planner.observed_support), model_id=correction.model_id,
                      route=None, planning=None, independent={}, arrived_threshold_m=RADIUS)
        if route is not None:
            policy = {}
            state = planner.evaluate(route, record_policy=policy)
            record["planning"] = _estimate(state)
            expected = outcome.successes if origin == "accepted" else (
                outcome.best_successes if origin == "best_candidate" else None)
            if expected is not None and record["planning"]["arrivals"] != expected:
                raise RuntimeError(f"{method}: search and replay produced different arrival counts")
            record["route"] = route_record(graph, route, policy)
            arrays = {}
            for split in ("fit", "validation"):
                simulator = Simulator(graph, drift[split], correction, count=validation_count, seed=2026)
                trace = []
                state = simulator.evaluate(route, trace=trace, policy=policy)
                distances = np.linalg.norm(state.actual - graph.goal_xy, axis=1)
                deviations, exits = corridor_measurements(graph, route, trace, CORRIDOR)
                record["independent"][split] = dict(
                    _estimate(state), corridor_exit_fraction=float(exits.mean()),
                    deviation_p95_m=float(np.quantile(deviations, .95)))
                arrays[f"{split}_distance_m"] = distances
                arrays[f"{split}_deviation_m"] = deviations
                arrays[f"{split}_corridor_exit"] = exits
                if split == "fit":
                    arrays["fit_map_trace_xy_m"] = np.asarray([sample[:24] for sample in trace])
                    overlays[method] = (route, arrays["fit_map_trace_xy_m"], exits[:24])
            temporary = destination / f"{method}.partial.npz"
            np.savez_compressed(temporary, **arrays)
            temporary.replace(destination / f"{method}.npz")
        save_json(path, record)
        records[method] = record
    for method, record in records.items():
        saved = record["route"]
        if saved and method not in overlays:
            route = [graph.edges[i] for i in saved["edge_ids"]]
            with np.load(destination / f"{method}.npz") as data:
                overlays[method] = (route, data["fit_map_trace_xy_m"], data["fit_corridor_exit"][:24])
    partial_map = destination / "routes.partial.png"
    write_map(partial_map, scene, graph, overlays, CORRIDOR, method_names=METHODS,
              origins={method: record["origin"] for method, record in records.items()})
    partial_map.replace(destination / "routes.png")
    return records


def summary_row(record):
    keys = ("site", "method", "origin", "search_completed", "search_seconds", "peak_rss_mib",
            "expanded", "generated", "evaluated", "risk_pruned")
    row = {key: record.get(key) for key in keys}
    row["error"] = record.get("error")
    route = record["route"]
    row.update(duration_s=sum(route["durations_s"]) if route else None,
               length_m=route["length_m"] if route else None)
    for label, stats in (("search", record["planning"]), *(
            (key, record["independent"].get(key)) for key in ("fit", "validation"))):
        for metric in ("samples", "arrivals", "fraction", "lower_95", "corridor_exit_fraction", "deviation_p95_m"):
            row[f"{label}_{metric}"] = stats.get(metric) if stats else None
        row[f"{label}_passed"] = stats["lower_95"] >= THRESHOLD if stats else None
        row[f"{label}_supported_events"] = stats["corrections"].get("supported", 0) if stats else None
        row[f"{label}_unsupported_events"] = stats["corrections"].get("unsupported", 0) if stats else None
    return row


def plot_distances(directory, rows):
    import matplotlib.pyplot as plt

    fig, panels = plt.subplots(len(SITES), 2, figsize=(11, 13), layout="constrained")
    for axes, site in zip(panels, SITES):
        for ax, split in zip(axes, ("fit", "validation")):
            for row in rows:
                if row["site"] != site or row["origin"] in ("no_route", "error"):
                    continue
                with np.load(directory / site / f"{row['method']}.npz") as data:
                    values = np.sort(data[f"{split}_distance_m"])
                ax.step(values, np.arange(1, len(values) + 1) / len(values),
                        where="post", label=row["method"])
            ax.axvline(RADIUS, color="black", linestyle=":")
            ax.set(title=f"{site} · {split}", xlabel="Terminal error (m)", ylabel="Cumulative fraction")
    handles, labels = panels[0, 0].get_legend_handles_labels()
    if handles:
        panels[0, 0].legend(handles, labels, fontsize=7)
    fig.savefig(directory / "terminal_error.png", dpi=150)
    plt.close(fig)


def export_code(directory):
    entry = ("scripts.arrival_experiment.preflight.replay",
             "scripts.arrival_experiment.preflight.colab_setup",
             "scripts.arrival_experiment.preflight.smoke_worlds",
             "scripts.arrival_experiment.gazebo_transport",
             "scripts.visibility_localization.colab")
    notebooks = sorted(Path(__file__).parent.glob("preflight_*.ipynb"))
    for path in (*local_sources(entry), ROOT / "requirements.txt", *notebooks):
        relative = (Path(path.name) if path.suffix == ".ipynb" else path.relative_to(ROOT))
        target = directory / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(path.read_text(encoding="utf-8-sig").encode("utf-8"))


def ensure_world(files, routes, directory):
    manifest = directory / "world.json"
    if manifest.is_file():
        world = read_json(manifest)
        if all((directory / name).is_file() for name in (world["world"], *world["assets"])):
            return
    print(f"{directory.parent.name} / exporting Gazebo terrain", flush=True)
    export_world(files, routes, directory, crs=CRS, clearance=ALTITUDE)


def write_campaign_report(directory, errors):
    rows = []
    for site in SITES:
        for method in METHODS:
            path = directory / site / f"{method}.json"
            if path.is_file():
                record = read_json(path)
            elif site in errors:
                record = dict(site=site, method=method, origin="error", route=None, planning=None,
                              independent={}, error=errors[site])
            else:
                continue
            rows.append(summary_row(record))
    temporary = directory / "summary.partial.csv"
    if rows:
        write_table(temporary, rows)
        temporary.replace(directory / "summary.csv")
    save_json(directory / "errors.json", errors)
    return rows


def check_site_update(previous, manifest, output, site):
    for key, value in manifest.items():
        if key not in ("source_sha256", "code_sha256", "campaign_id") and previous.get(key) != value:
            raise ValueError(f"Campaign setting {key} changed. Use a new output directory.")
    before = previous["source_sha256"][site]
    after = manifest["source_sha256"][site]
    changed = {key for key in before.keys() | after.keys() if before.get(key) != after.get(key)}
    results = output / "results" / site
    has_checkpoints = any((results / f"{method}.json").exists() for method in METHODS)
    if changed and (changed != {"mission_points"} or has_checkpoints
                    or (output / "work" / site / "scene_edges.npz").exists()):
        raise ValueError(f"Cannot reuse this campaign for the changed {site} inputs. Use a new output directory.")
    recorded_code = previous.get("site_code_sha256", {}).get(site, previous["code_sha256"])
    if has_checkpoints and recorded_code != manifest["code_sha256"]:
        raise ValueError(f"{site} already has results from different code. Use a new output directory.")


def campaign(source_root, output, *, only_site=None):
    print("Checking campaign inputs and source fingerprints", flush=True)
    selected = (only_site,) if only_site else SITES
    run_manifest = output / "manifest.json"
    previous = read_json(run_manifest) if run_manifest.is_file() else None
    if only_site and previous is None:
        raise ValueError("--site requires an existing campaign directory")
    sources = {site: site_sources(source_root, site, SITES[site]) for site in selected}
    fingerprints = dict(previous["source_sha256"]) if only_site else {}
    fingerprints.update({site: {k: file_hash(p) for k, p in items.items() if p}
                         for site, items in sources.items()})
    models = {"segments.csv": ROOT / INPUTS["segments.csv"],
              "frozen_run.json": ROOT / INPUTS["frozen_run.json"],
              f"models/{MODEL}.json": ROOT / MODEL_DIR / "models" / f"{MODEL}.json"}
    manifest = dict(schema=1, crs=CRS, radius_m=RADIUS, search_seconds=LIMIT,
                    threshold=THRESHOLD, altitude_agl_m=ALTITUDE, airspeed_mps=AIRSPEED,
                    search_draws=SEARCH_COUNT, independent_draws=VALIDATION_COUNT,
                    search_seed=42, independent_seed=2026,
                    sites={site: dict(gazebo=site != SITE_S2, rgb_resolution_m=10 if site == SITE_S2 else .5)
                           for site in SITES},
                    source_sha256=fingerprints,
                    model_sha256={name: file_hash(path) for name, path in models.items()},
                    config_sha256=file_hash(TEMPLATE))
    manifest["campaign_id"] = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    manifest["code_sha256"] = {str(p.relative_to(ROOT)): file_hash(p)
                               for module in ("arrival_experiment", "arrival_experiment/preflight",
                                              "planning_core", "route_planning",
                                              "pipeline/chance_constrained", "pipeline/utils")
                               for p in sorted((ROOT / "scripts" / module).glob("*.py"))
                               if not p.name.startswith("test_")}
    if only_site:
        check_site_update(previous, manifest, output, only_site)
        site_code = dict(previous.get("site_code_sha256", {}))
        site_code[only_site] = manifest["code_sha256"]
        manifest.update(code_sha256=previous["code_sha256"], site_code_sha256=site_code)
    elif previous is not None and previous != manifest:
        raise ValueError("Sources, configuration or code changed. Use a new output directory.")
    output.mkdir(parents=True, exist_ok=True)
    save_json(run_manifest, manifest)
    for group in ("code", "inputs", "results"):
        directory = output / group
        directory.mkdir(exist_ok=True)
        save_json(directory / "manifest.json", manifest)
    for name, path in models.items():
        target = output / "inputs" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        copyfile(path, target)
    errors_path = output / "results" / "errors.json"
    errors = read_json(errors_path) if errors_path.is_file() else {}
    for site, items in sources.items():
        results = output / "results" / site
        try:
            print(f"{site} / preparing source rasters", flush=True)
            area, files, artifact = prepare_site(site, items, output / "inputs" / site, output / "work" / site)
            records = plan_site(site, area, files, artifact, results, output / "inputs")
            if site != SITE_S2:
                route_data = {method: r["route"] for method, r in records.items() if r["route"]}
                if route_data:
                    ensure_world(files, route_data, results / "gazebo")
            errors.pop(site, None)
        except Exception as error:
            errors[site] = f"{type(error).__name__}: {error}"
            print(f"{site}: {errors[site]}", flush=True)
        rows = write_campaign_report(output / "results", errors)
    plot_distances(output / "results", rows)
    export_code(output / "code")
    for group in ("code", "inputs", "results"):
        print(f"Packaging {group}.zip", flush=True)
        make_archive(str(output / f"{group}.partial"), "zip", root_dir=output, base_dir=group)
        (output / f"{group}.partial.zip").replace(output / f"{group}.zip")
    failed = [site for site in selected if site in errors]
    if failed:
        raise RuntimeError(f"Incomplete sites: {', '.join(failed)}. See results/errors.json in {output}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--site", choices=SITES, help="Update one site in an existing campaign")
    args = parser.parse_args()
    campaign(args.source_root.resolve(), args.output.resolve(), only_site=args.site)


if __name__ == "__main__":
    main()

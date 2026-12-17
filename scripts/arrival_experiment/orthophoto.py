"""Run the existing georeferenced planner against marked orthophoto sites."""

import argparse
from pathlib import Path

from scripts.pipeline.chance_constrained.build_inputs import build_inputs
from scripts.route_planning.run import run_experiment

from .planning import METHODS, read_json, save_json


def plan_orthophoto(dataset, inputs, output, radius):
    # A dataset may supply its own annotations. Use the packaged project
    # annotations for a known site when only its rasters were uploaded.
    bundled_markup = inputs / "markup" / dataset.name
    sources = {"rgb_image": dataset / "ortho.tif", "dem": dataset / "dem.tif"}
    for key, name in (("aoi", "aoi.geojson"), ("mission_points", "start_goal.geojson"),
                      ("nfz", "no_fly_zone.geojson"), ("visibility_zones", "low_visibility.geojson")):
        user_file = dataset / name
        selected = user_file if user_file.is_file() else bundled_markup / name
        sources[key] = selected if selected.is_file() or key in ("aoi", "mission_points") else None
    bundle_files = ("orthophoto_scene.json", "orthophoto_planning.json", "segments.csv",
                    "frozen_run.json", "models/forest_geometry_no_visibility.json")
    required = [*(path for path in sources.values() if path is not None),
                *(inputs / name for name in bundle_files)]
    missing = [path for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing orthophoto inputs:\n" + "\n".join(map(str, missing)))
    scene_config = read_json(inputs / "orthophoto_scene.json")
    planner = read_json(inputs / "orthophoto_planning.json")
    scene_config["sources"] = {key: str(path.resolve()) if path is not None else None
                               for key, path in sources.items()}
    # This comparison uses the nominal setting at 60 m AGL and 10 m/s.
    scene_config["operating_points"] = dict(altitudes_agl_m=[60.], airspeeds_mps=[10.])
    scene_config["scenarios"] = [scene_config["scenarios"][0]]
    output.mkdir(parents=True, exist_ok=False)
    scene_path = output / "scene_config.json"
    save_json(scene_path, scene_config)
    _, artifact, _ = build_inputs(scene_path, output / "scene")
    planner.update(scene=str(artifact.resolve()), segments=str((inputs / "segments.csv").resolve()),
                   frozen_run=str((inputs / "frozen_run.json").resolve()), arrival_radius_m=radius,
                   search_seconds=300, models=["forest_geometry_no_visibility"])
    planner_path = output / "planning_config.json"
    save_json(planner_path, planner)
    run_experiment(planner_path, output / "planning", only_methods=tuple(METHODS))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--radius", type=int, choices=(5, 10), default=5)
    args = parser.parse_args()
    plan_orthophoto(args.dataset, args.inputs, args.output, args.radius)


if __name__ == "__main__":
    main()


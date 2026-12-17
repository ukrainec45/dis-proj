"""Export the arrival experiment files that a Colab notebook reads from Drive."""

import ast
import argparse
from importlib.util import resolve_name
from pathlib import Path
from shutil import copyfile


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = Path(__file__).resolve().parent
ENTRY_POINTS = (
    "scripts.arrival_experiment.scene",
    "scripts.arrival_experiment.sensor",
    "scripts.arrival_experiment.planning",
    "scripts.arrival_experiment.report",
    "scripts.visibility_localization.colab",
)
SUPPORT_FILES = (
    "scripts/arrival_experiment/build_openvins.sh",
    "scripts/arrival_experiment/openvins_runner.cpp",
    "scripts/pipeline/chance_constrained/propagation/ubuntu/openvins_v2.7_jazzy.patch",
    "scripts/visibility_localization/requirements-colab.txt",
    "scripts/visibility_localization/requirements-roma-colab.txt",
)
MODEL_DIR = "scripts/correction_models/results/models-v3-cusolver"
INPUTS = {
    "segments.csv": "scripts/pipeline/chance_constrained/propagation/results/"
                    "bell412-dataset1-nominal-v1/model/segments.csv",
    "frozen_run.json": f"{MODEL_DIR}/frozen_run.json",
    "models/forest_map_no_visibility.json": f"{MODEL_DIR}/models/forest_map_no_visibility.json",
}
ORTHO_INPUTS = {
    "orthophoto_scene.json": "configs/chance_constrained/pyatka.example.json",
    "orthophoto_planning.json": "scripts/route_planning/pyatka_full_5m.json",
    "models/forest_geometry_no_visibility.json": f"{MODEL_DIR}/models/forest_geometry_no_visibility.json",
}
for site in ("Pyatka", "Agro"):
    markup = f"path_planning/pre_fligth/{site}"
    for target, source in (("aoi.geojson", "aoi_.geojson" if site == "Agro" else "aoi.geojson"),
                           ("start_goal.geojson", "start_goal_.geojson"),
                           ("no_fly_zone.geojson", "no_fly_zone.geojson"),
                           ("low_visibility.geojson", "low_visibility.geojson")):
        ORTHO_INPUTS[f"markup/{site}/{target}"] = f"{markup}/{source}"


def local_sources(entry_points=ENTRY_POINTS):
    files = set()
    pending = list(entry_points)
    while pending:
        module = pending.pop()
        if not (module == "scripts" or module.startswith("scripts.")):
            continue
        base = ROOT.joinpath(*module.split("."))
        package = base / "__init__.py"
        source = package if package.is_file() else base.with_suffix(".py")
        if source in files or not source.is_file():
            continue
        files.add(source)
        parent, _, _ = module.rpartition(".")
        if parent:
            pending.append(parent)
        for node in ast.walk(ast.parse(source.read_text(encoding="utf-8-sig"))):
            if isinstance(node, ast.Import):
                pending.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                target = node.module or ""
                if node.level:
                    target = resolve_name("." * node.level + target, module if source == package else parent)
                pending.append(target)
                pending.extend(f"{target}.{alias.name}" for alias in node.names)
    return sorted(files | {ROOT / filename for filename in SUPPORT_FILES})


def export(output=OUTPUT, *, gazebo=False):
    extra = ("scripts.arrival_experiment.gazebo", "scripts.arrival_experiment.visualize",
             "scripts.arrival_experiment.gazebo_transport", "scripts.arrival_experiment.orthophoto",
             "scripts.arrival_experiment.orthophoto_sensor") if gazebo else ()
    inputs = {**INPUTS, **ORTHO_INPUTS} if gazebo else INPUTS
    sources = local_sources((*ENTRY_POINTS, *extra))
    files = [*sources, *(ROOT / path for path in inputs.values())]
    for path in files:
        if not path.is_file():
            raise FileNotFoundError(path)
    for path in sources:
        target = output / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        # Use Unix line endings for the Bash script and patch copied from Windows.
        target.write_bytes(path.read_text(encoding="utf-8-sig").encode("utf-8"))
    for target_name, source_name in inputs.items():
        target = output / "inputs" / target_name
        target.parent.mkdir(parents=True, exist_ok=True)
        copyfile(ROOT / source_name, target)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gazebo", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    default = OUTPUT / "gazebo" if args.gazebo else OUTPUT
    print(export(args.output or default, gazebo=args.gazebo))

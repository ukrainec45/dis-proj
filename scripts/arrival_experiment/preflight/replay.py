"""Load a precomputed route and render it in Gazebo Harmonic."""

import argparse
from contextlib import ExitStack, contextmanager
import os
from pathlib import Path

import cv2
import numpy as np

from ..gazebo import MODES, open_gazebo
from ..planning import read_json, save_json
from ..scene import RendererStartupError, SENSOR_TILT_DEG
from .colab_setup import gazebo_python
from .smoke import SmokeRenderer


def read_case(bundle, site, method, *, smoke=False):
    paths = [bundle / group / "manifest.json" for group in ("inputs", "results", "code")]
    manifests = [read_json(path) for path in paths]
    if any(manifest != manifests[0] for manifest in manifests[1:]):
        raise ValueError("Use the code, inputs, and results from the same campaign")
    if not manifests[0]["sites"][site]["gazebo"]:
        raise ValueError(f"{site} contains planning results only")
    results = bundle / "results" / site
    world_dir = bundle / "smoke_worlds" / site if smoke else results / "gazebo"
    case = read_json(results / f"{method}.json")
    if case["route"] is None:
        raise ValueError(f"No route was saved for {site}/{method} ({case['origin']})")
    metadata = read_json(world_dir / "world.json")
    if smoke and metadata.get("smoke_condition") not in ("dense_smoke", "clear_control"):
        raise ValueError(f"No smoke scenario metadata for {site}")
    for name in (metadata["world"], *metadata["assets"]):
        if Path(name).name != name or not (world_dir / name).is_file():
            raise ValueError(f"Missing or invalid world asset {name}")
    route = dict(metadata["routes"][method], task=site)
    if not route["coverage_complete"]:
        raise ValueError(f"{site}/{method} leaves the textured terrain coverage")
    expected = np.asarray(case["route"]["xy_m"]) - np.asarray(metadata["origin_xyz_m"][:2])
    if (not np.array_equal(expected, route["xy"])
            or any(case["route"][key] != route[key]
                   for key in ("durations_s", "period_s", "sigma_by_event_m"))):
        raise ValueError("World route and planning result disagree")
    return case, route, metadata, world_dir / metadata["world"]


@contextmanager
def renderer_for(world, output, route, metadata, *, preview):
    pose = (*route["xy"][0], route["altitude_m"])
    errors = []
    with ExitStack() as stack:
        for mode in MODES:
            try:
                renderer = stack.enter_context(open_gazebo(
                    world, output / f"gazebo-{mode}.log", pose, tilt=SENSOR_TILT_DEG,
                    depth_far=metadata["depth_far_m"], graphics_mode=mode,
                    width=320 if preview else 1280, height=240 if preview else 960))
                break
            except RendererStartupError as error:
                errors.append(str(error))
        else:
            raise RendererStartupError("\n".join(errors))
        if "smoke" in metadata:
            settings = metadata["smoke"]
            renderer = SmokeRenderer(renderer, world.parent / settings["asset"], settings)
        yield renderer, mode


def preview_route(renderer, route, metadata, output, mode):
    xy = np.asarray(route["xy"])
    elapsed = np.r_[0., np.cumsum(route["durations_s"])]
    previews = {}
    for name, time in zip(("start", "midpoint", "goal"), (0., elapsed[-1] / 2, elapsed[-1])):
        position = [float(np.interp(time, elapsed, xy[:, axis])) for axis in (0, 1)]
        rgb, depth = renderer.capture((*position, route["altitude_m"]))
        valid = np.isfinite(depth) & (depth > .01) & (depth < metadata["depth_far_m"])
        if not cv2.imwrite(str(output / f"{name}_rgb.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
            raise OSError(f"Could not save {name} RGB frame")
        np.save(output / f"{name}_depth.npy", np.where(valid, depth, np.nan))
        contrast = float(rgb.reshape(-1, 3).std(axis=0).max())
        previews[name] = dict(time_s=float(time), xy_m=position, depth_coverage=float(valid.mean()),
                              rgb_contrast=contrast)
    probe = dict(graphics_mode=mode, samples=previews)
    if "smoke_condition" in metadata:
        probe["smoke_condition"] = metadata["smoke_condition"]
    save_json(output / "probe.json", probe)
    if any(sample["depth_coverage"] == 0 for sample in previews.values()):
        raise ValueError("Gazebo returned no valid depth at one or more checkpoints")


def sensor_trial(bundle, site, case, route, metadata, renderer, output, args):
    from scripts.correction_models.environment import verify_cuda_matmul
    from scripts.visibility_localization.backend import AnyVisLocBackend, localize
    from scripts.visibility_localization.core import defaults, file_hash

    from ..orthophoto_sensor import prepare_camera
    from ..sensor import run_trial

    if not all((args.openvins, args.anyvisloc, args.checkpoint)):
        raise ValueError("Sensor mode requires --openvins, --anyvisloc and --checkpoint")
    site_inputs = bundle / "inputs" / site
    sources = {key: site_inputs / f"{key}.tif" for key in ("rgb_image", "dem")}
    camera = dict(width=renderer.width, height=renderer.height, hfov=74., tilt=SENSOR_TILT_DEG)
    xy = np.asarray(case["route"]["xy_m"])
    span = np.ptp(xy, axis=0) + 400
    resolution = max(.5, float(np.sqrt(np.prod(span) / 50_000_000)), float(span.max() / 30_000))
    raster, rgb, origin, _ = prepare_camera(sources, metadata["crs"], xy,
                                            camera_ortho=None, map_resolution=resolution, camera=camera)
    if not np.array_equal(origin, metadata["origin_xyz_m"][:2]):
        raise ValueError("Reference and world origin disagree")
    raster.dem -= metadata["origin_xyz_m"][2]
    identity = dict(site=site, crs=metadata["crs"], origin=metadata["origin_xyz_m"], map_resolution_m=resolution,
                    map_sha256={k: file_hash(p) for k, p in sources.items()})
    reference = raster.reference(site, identity, rgb, float(np.nanmedian(raster.dem)))
    settings = dict(defaults(), matching_method="Roma", map_alignment="prior_yaw", reference_mode="aerial")
    verify_cuda_matmul()
    backend = AnyVisLocBackend(args.anyvisloc, settings, args.checkpoint)

    def correct(frame, prior, seed):
        return localize(backend, frame, renderer.K, np.zeros(5), reference, prior, "prior", seed)

    manifest = dict(reference=identity, route=route, localizer=backend.identity,
                    openvins=file_hash(args.openvins), openvins_feature_depth_m=metadata["depth_far_m"])
    if args.smoke:
        manifest["smoke_condition"] = metadata["smoke_condition"]
        if "smoke" in metadata:
            settings = metadata["smoke"]
            manifest["smoke"] = dict(settings, sha256=file_hash(bundle / "smoke_worlds" / site /
                                                                 settings["asset"]))
    path = output / "sensor.json"
    if path.is_file() and read_json(path) != manifest:
        raise ValueError("Sensor inputs changed. Use a new output directory.")
    save_json(path, manifest)
    for trial in range(1, args.trials + 1):
        if not (output / f"{trial:03}.json").is_file():
            run_trial(route, route["altitude_m"], trial, renderer, args.openvins, correct, output,
                      depth_limit=metadata["depth_far_m"], save_frames=True,
                      feature_max_depth_m=metadata["depth_far_m"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("site")
    parser.add_argument("method")
    parser.add_argument("output", type=Path)
    parser.add_argument("--trials", type=int, choices=range(0, 101), default=0, metavar="0..100")
    parser.add_argument("--openvins", type=Path)
    parser.add_argument("--anyvisloc", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--smoke", action="store_true", help="Use the regenerated smoke world bundle")
    args = parser.parse_args()
    case, route, metadata, world = read_case(args.bundle, args.site, args.method, smoke=args.smoke)
    os.environ["ARRIVAL_GAZEBO_PYTHON"] = gazebo_python()
    args.output.mkdir(parents=True, exist_ok=True)
    with renderer_for(world, args.output, route, metadata, preview=not args.trials) as (renderer, mode):
        if args.trials:
            sensor_trial(args.bundle, args.site, case, route, metadata, renderer, args.output, args)
        else:
            preview_route(renderer, route, metadata, args.output, mode)


if __name__ == "__main__":
    main()

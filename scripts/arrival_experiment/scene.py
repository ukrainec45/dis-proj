"""NaturalForest RGB/depth capture and metric reference in local ENU."""

import argparse
from contextlib import ExitStack, contextmanager
import json
import os
from pathlib import Path
from shutil import copyfile
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from scripts.visibility_localization.core import file_hash
from scripts.visibility_localization.data import load_reference


SCENE_ID = 3
RENDERER_RELEASE = "0.0.5"
GAZEBO_SCENE = "Gazebo woodland"
GAZEBO_BAYLANDS = "Gazebo Baylands"
GAZEBO_SCENES = (GAZEBO_SCENE, GAZEBO_BAYLANDS)
GAZEBO_RELEASE = "Gazebo Harmonic"
NADIR = np.diag([1., -1., -1.])
SENSOR_TILT_DEG = 2.
SENSOR_CAMERA_TO_ENU = Rotation.from_euler("x", SENSOR_TILT_DEG, degrees=True).as_matrix() @ NADIR
GRAPHICS_FLAGS = {"default": [], "glcore": ["-force-glcore"], "vulkan": ["-force-vulkan"],
                  "glcore-software": ["-force-glcore"], "vulkan-software": ["-force-vulkan"],
                  "glcore-direct": ["-force-glcore", "-force-gfx-direct"]}
AUTO_GRAPHICS = ("default", "glcore-software", "vulkan-software")


class RendererStartupError(RuntimeError):
    """Unity failed before delivering its first RGB-D frame."""


class Renderer:
    """Flightlib 0.0.5 wire protocol with one downward-looking camera."""

    def __init__(self, publisher, subscriber, width=960, height=720, hfov=74, tilt=0., with_depth=True):
        self.publisher, self.subscriber = publisher, subscriber
        self.width, self.height = width, height
        self.tilt = tilt
        self.with_depth = with_depth
        self.image_count = 2 if with_depth else 1
        focal = width / (2 * np.tan(np.deg2rad(hfov / 2)))
        self.vfov = float(np.rad2deg(2 * np.arctan(height / (2 * focal))))
        self.K = np.array([[focal, 0, (width - 1) / 2],
                           [0, focal, (height - 1) / 2], [0, 0, 1]])
        self.frame_id = 0

    def vehicle(self, pose):
        east, north, up = map(float, pose)
        angle = np.deg2rad(90 - self.tilt) / 2
        return {"ID": "quadrotor0", "position": [east, up, north],
                "rotation": [float(np.sin(angle)), 0., 0., float(np.cos(angle))], "size": [.001, .001, .001],
                "hasCollisionCheck": False, "lidars": [], "cameras": [{
                    "ID": "quadrotor0_0", "width": self.width, "height": self.height,
                    "fov": self.vfov, "channels": 3, "nearClipPlane": [.01] * 4,
                    "farClipPlane": [1000., 100., 1000., 1000.], "depthScale": .2,
                    "T_BC": np.eye(4).ravel().tolist(), "isDepth": False,
                    "enabledLayers": [self.with_depth, False, False], "outputIndex": 0,
                }]}

    def send(self, message):
        self.publisher.send_multipart([b"Pose", json.dumps(message).encode()])

    def connect(self, pose, process, timeout=90):
        started = monotonic()
        deadline = started + timeout
        while monotonic() < deadline and process.poll() is None:
            self.send({"scene_id": SCENE_ID, "vehicles": [self.vehicle(pose)], "objects": []})
            if self.subscriber.poll(200):
                message = self.subscriber.recv_multipart()
                metadata = json.loads(message[0])
                # Unity emits one ready packet. A frame with ID 0 after a
                # settings message also confirms it reached the render loop.
                if (metadata.get("ready") is True
                        or (len(message) == self.image_count + 1 and metadata.get("frame_id") == 0)):
                    return
        exit_code = process.poll()
        if exit_code is not None:
            raise RuntimeError(f"Unity exited with code {exit_code} before confirming NaturalForest initialization")
        raise TimeoutError(f"Unity did not confirm NaturalForest initialization within {monotonic() - started:.1f} s")

    def capture(self, pose):
        self.frame_id += 1
        self.send({"frame_id": self.frame_id, "vehicles": [self.vehicle(pose)], "objects": []})
        deadline = monotonic() + 20
        while monotonic() < deadline and self.subscriber.poll(max(1, int((deadline - monotonic()) * 1000))):
            metadata, *images = self.subscriber.recv_multipart()
            if json.loads(metadata).get("frame_id") != self.frame_id:
                continue
            if len(images) != self.image_count:
                raise RuntimeError(f"Expected {self.image_count} image buffers from Flightmare, got {len(images)}")
            shape = (self.height, self.width)
            rgb = np.frombuffer(images[0], np.uint8).reshape(*shape, 3)[::-1].copy()
            depth = np.frombuffer(images[1], "<f4").reshape(shape)[::-1] * 100 if self.with_depth else None
            return rgb, depth
        raise TimeoutError(f"Unity did not return frame {self.frame_id}")


def graphics_environment(mode):
    env = os.environ.copy()
    if mode in ("glcore-software", "glcore-direct"):
        env.update(LIBGL_ALWAYS_SOFTWARE="true", GALLIUM_DRIVER="llvmpipe")
    elif mode == "vulkan-software":
        drivers = sorted(Path("/usr/share/vulkan/icd.d").glob("lvp_icd*.json"))
        if not drivers:
            raise RendererStartupError("Mesa lavapipe ICD is missing")
        env.update(VK_DRIVER_FILES=str(drivers[0]), VK_ICD_FILENAMES=str(drivers[0]))
    return env


@contextmanager
def local_player_logs(destination):
    """Keep Unity's high-volume log writes off mounted cloud storage."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="naturalforest-unity-") as directory:
        local = Path(directory) / "unity.log"
        local_console = local.with_suffix(".console.log")
        try:
            yield local, local_console
        finally:
            for source, target in ((local, destination),
                                   (local_console, destination.with_suffix(".console.log"))):
                if source.is_file():
                    copyfile(source, target)


@contextmanager
def open_renderer(executable, log, pose, *, width=960, height=720, tilt=0., graphics_mode=None,
                  with_depth=True):
    import zmq

    executable, log = Path(executable).resolve(strict=True), Path(log).resolve()
    mode = graphics_mode or os.environ.get("ARRIVAL_UNITY_GRAPHICS", "auto")
    if mode == "auto":
        mode = "default"
    if mode not in GRAPHICS_FLAGS:
        raise ValueError(f"Unknown Unity graphics mode: {mode}")
    flags = GRAPHICS_FLAGS[mode]
    env = graphics_environment(mode)
    with zmq.Context() as context, context.socket(zmq.PUB) as pub, context.socket(zmq.SUB) as sub:
        for socket in (pub, sub):
            socket.linger = 0
        pub.bind("tcp://127.0.0.1:10253")
        sub.bind("tcp://127.0.0.1:10254")
        sub.subscribe(b"")
        renderer = Renderer(pub, sub, width, height, tilt=tilt, with_depth=with_depth)
        with local_player_logs(log) as (local_log, local_console), local_console.open("wb") as console:
            process = subprocess.Popen([str(executable), *flags, "-client-ip", "127.0.0.1",
                                        "-screen-fullscreen", "0", "-screen-width", str(width),
                                        "-screen-height", str(height),
                                        "-logFile", str(local_log)], cwd=executable.parent,
                                       stdout=console, stderr=subprocess.STDOUT, env=env)
            try:
                try:
                    renderer.connect(pose, process)
                    renderer.capture(pose)
                except (RuntimeError, TimeoutError) as exc:
                    raise RendererStartupError(f"{mode}: {exc} ({log})") from exc
                yield renderer
            finally:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()


def points_from_depth(depth, K, pose):
    valid = np.isfinite(depth) & (depth > .01) & (depth < 99.5)
    rows, cols = np.nonzero(valid)
    z = depth[rows, cols]
    xyz = np.column_stack([(cols - K[0, 2]) * z / K[0, 0],
                           -(rows - K[1, 2]) * z / K[1, 1], -z]) + pose
    return xyz, valid


def cell_indices(xyz, origin, resolution, shape):
    cols, rows = np.rint((xyz[:, :2] * [1, -1] - origin) / resolution).astype(int).T
    inside = (rows >= 0) & (rows < shape[0]) & (cols >= 0) & (cols < shape[1])
    return rows[inside], cols[inside], inside


def splat(rgb_map, dsm, rgb, xyz, origin, resolution):
    rows, cols, inside = cell_indices(xyz, origin, resolution, dsm.shape)
    height = xyz[inside, 2]
    pixels = rows * dsm.shape[1] + cols
    # Sort by height within each pixel and select one winner deterministically.
    order = np.lexsort((-height, pixels))
    _, first = np.unique(pixels[order], return_index=True)
    top = order[first]
    top = top[height[top] > dsm[rows[top], cols[top]]]
    dsm[rows[top], cols[top]] = height[top]
    rgb_map[rows[top], cols[top]] = rgb[inside][top]


def build_reference(renderer, output, *, center, altitude, span, resolution, renderer_sha256,
                    graphics_mode="default", scene="NaturalForest", renderer_release=RENDERER_RELEASE):
    output = Path(output)
    if (output / "reference.json").exists():
        raise FileExistsError(output / "reference.json")
    if not np.isfinite([*center, altitude, span, resolution]).all() or min(span, resolution) <= 0:
        raise ValueError("finite centre, altitude, positive span and resolution required")
    side = round(span / resolution)
    if not 16 <= side <= 4096:
        raise ValueError("map side must be between 16 and 4096 pixels")
    origin = np.array([center[0], -center[1]]) - (side - 1) * resolution / 2
    rgb_map = np.zeros((side, side, 3), np.uint8)
    dsm = np.full((side, side), -np.inf, np.float32)
    poses = [(center[0] + dx, center[1] + dy, altitude)
             for dx in (-span / 3, 0, span / 3) for dy in (-span / 3, 0, span / 3)]
    started = monotonic()
    for pose in poses:
        rgb, depth = renderer.capture(pose)
        xyz, valid = points_from_depth(depth, renderer.K, pose)
        splat(rgb_map, dsm, rgb[valid], xyz, origin, resolution)

    # A separately rendered view with both a translation and a height change.
    check_pose = (center[0] + span / 11, center[1] + span / 13, altitude - 6)
    rgb, depth = renderer.capture(check_pose)
    xyz, valid = points_from_depth(depth, renderer.K, check_pose)
    rows, cols, inside = cell_indices(xyz, origin, resolution, dsm.shape)
    overlap = np.isfinite(dsm[rows, cols])
    height_error = np.abs(xyz[inside, 2][overlap] - dsm[rows[overlap], cols[overlap]])
    aligned = np.flatnonzero(overlap)[height_error <= 2]
    rgb_error = (float(np.median(np.abs(rgb[valid][inside][aligned].astype(float)
                                       - rgb_map[rows[aligned], cols[aligned]]))) if len(aligned) else 255.)
    coverage = float(np.mean(np.isfinite(dsm)))
    agreement = float(np.mean(height_error <= 2)) if len(height_error) else 0.
    spatial_contrast = float(rgb.reshape(-1, 3).std(axis=0).max())
    if coverage < .8 or len(height_error) < 1000 or agreement < .65 or spatial_contrast < 5 or rgb_error > 45:
        raise ValueError(f"{scene} map validation failed: coverage={coverage:.3f}, "
                         f"overlap={len(height_error)}, heights within 2 m={agreement:.3f}, "
                         f"median colour error={rgb_error:.1f}/255")

    dsm[~np.isfinite(dsm)] = np.nan
    output.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output / "rgb.png"), cv2.cvtColor(rgb_map, cv2.COLOR_RGB2BGR)):
        raise OSError("Could not write RGB map")
    np.save(output / "dsm.npy", dsm)
    np.savez_compressed(output / "holdout_view.npz", rgb=rgb, depth=depth, K=renderer.K,
                        pose=check_pose, camera_to_enu=NADIR)
    metadata = dict(scene=scene, renderer_release=renderer_release,
                    renderer_sha256=renderer_sha256, graphics_mode=graphics_mode, frame="local ENU metres",
                    image_shape=[renderer.height, renderer.width], K=renderer.K.tolist(),
                    mapping_poses=poses, holdout_pose=check_pose, coverage=coverage,
                    holdout_height_agreement=agreement, overlap_samples=len(height_error),
                    holdout_median_colour_error=rgb_error,
                    capture_seconds=monotonic() - started, modes={"satellite": {
                        "map_path": "rgb.png", "dsm_path": "dsm.npy",
                        "map_resolution": [resolution] * 2, "dsm_resolution": [resolution] * 2,
                        "map_origin_local": origin.tolist(), "dsm_origin_local": [0, 0],
                    }})
    staging = output / "reference.partial"
    staging.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    staging.replace(output / "reference.json")
    return metadata


def read_reference(path):
    path = Path(path)
    metadata = json.loads(path.read_text(encoding="utf-8"))
    scene = metadata["scene"]
    release = RENDERER_RELEASE if scene == "NaturalForest" else None
    if scene in GAZEBO_SCENES:
        release = GAZEBO_RELEASE
    if not release or metadata["frame"] != "local ENU metres" or metadata["renderer_release"] != release:
        raise ValueError("Expected a supported local ENU reference")
    reference = load_reference(path)
    if (reference.bgr.shape[:2] != reference.dsm.shape
            or not np.array_equal(reference.origin, reference.dsm_origin)
            or not np.array_equal(reference.resolution, reference.dsm_resolution)):
        raise ValueError("RGB and DSM must align")
    return reference, metadata


def capture_reference(executable, output, *, center, altitude, span, resolution):
    preference = os.environ.get("ARRIVAL_UNITY_GRAPHICS", "auto")
    modes = AUTO_GRAPHICS if preference == "auto" else (preference,)
    fingerprint = file_hash(executable)
    errors = []
    with ExitStack() as stack:
        for mode in modes:
            log = output / "startup" / mode / "unity.log"
            print(f"Trying Flightmare graphics mode {mode}", flush=True)
            try:
                renderer = stack.enter_context(open_renderer(executable, log, (*center, altitude),
                                                             width=1280, height=960, graphics_mode=mode))
            except RendererStartupError as exc:
                errors.append(str(exc))
                print(exc, flush=True)
                continue
            return build_reference(renderer, output, center=center, altitude=altitude, span=span,
                                   resolution=resolution, renderer_sha256=fingerprint, graphics_mode=mode)
    raise RendererStartupError("NaturalForest startup failed in every requested mode:\n" + "\n".join(errors))


def probe_camera(executable, output, *, pose, with_depth):
    mode = "rgbd" if with_depth else "rgb"
    directory = output / "probes" / mode
    graphics_mode = os.environ.get("ARRIVAL_UNITY_GRAPHICS", "auto")
    if graphics_mode == "auto":
        graphics_mode = "glcore-direct"
    print(f"Testing NaturalForest {mode} at 320×240 with {graphics_mode}", flush=True)
    with open_renderer(executable, directory / "unity.log", pose, width=320, height=240,
                       graphics_mode=graphics_mode, with_depth=with_depth) as renderer:
        rgb, depth = renderer.capture(pose)
    contrast = float(rgb.reshape(-1, 3).std(axis=0).max())
    if contrast < 5:
        raise ValueError(f"Flightmare replied but the {mode} frame has little spatial contrast ({contrast:.2f})")
    if not cv2.imwrite(str(directory / "rgb.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
        raise OSError("Could not save the diagnostic frame")
    result = {"probe": mode, "rgb_contrast": contrast}
    if depth is not None:
        _, valid = points_from_depth(depth, renderer.K, pose)
        result["valid_depth_fraction"] = float(valid.mean())
        if not valid.any():
            raise ValueError("Flightmare replied but no valid depth pixels were returned")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("renderer", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--center", nargs=2, type=float, default=(0., 0.))
    parser.add_argument("--altitude", type=float, default=65.)
    parser.add_argument("--span", type=float, default=120.)
    parser.add_argument("--resolution", type=float, default=.1)
    parser.add_argument("--probe", choices=("rgb", "rgbd"), help="Render one diagnostic view without mapping")
    args = parser.parse_args()
    if args.probe:
        result = probe_camera(args.renderer, args.output, pose=(*args.center, args.altitude),
                              with_depth=args.probe == "rgbd")
    else:
        result = capture_reference(args.renderer, args.output, center=args.center, altitude=args.altitude,
                                   span=args.span, resolution=args.resolution)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

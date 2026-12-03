"""NaturalForest RGB/depth capture and metric reference in local ENU."""

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
from time import monotonic

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from scripts.visibility_localization.core import file_hash
from scripts.visibility_localization.data import load_reference


SCENE_ID = 3
RENDERER_RELEASE = "0.0.5"
NADIR = np.diag([1., -1., -1.])
SENSOR_TILT_DEG = 2.
SENSOR_CAMERA_TO_ENU = Rotation.from_euler("x", SENSOR_TILT_DEG, degrees=True).as_matrix() @ NADIR


class Renderer:
    """Flightlib 0.0.5 wire protocol with one downward-looking camera."""

    def __init__(self, publisher, subscriber, width=960, height=720, hfov=74, tilt=0.):
        self.publisher, self.subscriber = publisher, subscriber
        self.width, self.height = width, height
        self.tilt = tilt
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
                    "enabledLayers": [True, False, False], "outputIndex": 0,
                }]}

    def send(self, message):
        self.publisher.send_multipart([b"Pose", json.dumps(message).encode()])

    def connect(self, pose, process, timeout=90):
        deadline = monotonic() + timeout
        while monotonic() < deadline and process.poll() is None:
            self.send({"scene_id": SCENE_ID, "vehicles": [self.vehicle(pose)], "objects": []})
            if self.subscriber.poll(200):
                message = self.subscriber.recv_multipart()
                if json.loads(message[0]).get("ready") is True:
                    return
        raise RuntimeError("NaturalForest handshake failed. See the Unity player log.")

    def capture(self, pose):
        self.frame_id += 1
        self.send({"frame_id": self.frame_id, "vehicles": [self.vehicle(pose)], "objects": []})
        deadline = monotonic() + 20
        while monotonic() < deadline and self.subscriber.poll(max(1, int((deadline - monotonic()) * 1000))):
            metadata, *images = self.subscriber.recv_multipart()
            if json.loads(metadata).get("frame_id") != self.frame_id:
                continue
            if len(images) != 2:
                raise RuntimeError("Expected RGB and float32 depth from Flightmare 0.0.5")
            shape = (self.height, self.width)
            rgb = np.frombuffer(images[0], np.uint8).reshape(*shape, 3)[::-1].copy()
            depth = np.frombuffer(images[1], "<f4").reshape(shape)[::-1] * 100
            return rgb, depth
        raise TimeoutError(f"Unity did not return frame {self.frame_id}")


@contextmanager
def open_renderer(executable, log, pose, *, width=960, height=720, tilt=0.):
    import zmq

    executable, log = Path(executable).resolve(strict=True), Path(log).resolve()
    log.parent.mkdir(parents=True, exist_ok=True)
    api = os.environ.get("ARRIVAL_UNITY_GRAPHICS", "auto")
    graphics = {"auto": [], "vulkan": ["-force-vulkan"], "glcore": ["-force-glcore"]}
    if api not in graphics:
        raise ValueError("ARRIVAL_UNITY_GRAPHICS must be auto, vulkan or glcore")
    with zmq.Context() as context, context.socket(zmq.PUB) as pub, context.socket(zmq.SUB) as sub:
        for socket in (pub, sub):
            socket.linger = 0
        pub.bind("tcp://127.0.0.1:10253")
        sub.bind("tcp://127.0.0.1:10254")
        sub.subscribe(b"")
        renderer = Renderer(pub, sub, width, height, tilt=tilt)
        with log.with_suffix(".console.log").open("wb") as console:
            process = subprocess.Popen([str(executable), *graphics[api], "-client-ip", "127.0.0.1",
                                        "-screen-width", "960", "-screen-height", "720",
                                        "-logFile", str(log)], cwd=executable.parent,
                                       stdout=console, stderr=subprocess.STDOUT)
            try:
                renderer.connect(pose, process)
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


def build_reference(renderer, output, *, center, altitude, span, resolution, renderer_sha256):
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
        raise ValueError(f"NaturalForest map validation failed: coverage={coverage:.3f}, "
                         f"overlap={len(height_error)}, heights within 2 m={agreement:.3f}, "
                         f"median colour error={rgb_error:.1f}/255")

    dsm[~np.isfinite(dsm)] = np.nan
    output.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output / "rgb.png"), cv2.cvtColor(rgb_map, cv2.COLOR_RGB2BGR)):
        raise OSError("Could not write RGB map")
    np.save(output / "dsm.npy", dsm)
    np.savez_compressed(output / "holdout_view.npz", rgb=rgb, depth=depth, K=renderer.K,
                        pose=check_pose, camera_to_enu=NADIR)
    metadata = dict(scene="NaturalForest", renderer_release=RENDERER_RELEASE,
                    renderer_sha256=renderer_sha256, frame="local ENU metres",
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
    if (metadata["scene"] != "NaturalForest" or metadata["frame"] != "local ENU metres"
            or metadata["renderer_release"] != RENDERER_RELEASE):
        raise ValueError("Expected a NaturalForest local metric reference")
    reference = load_reference(path)
    if (reference.bgr.shape[:2] != reference.dsm.shape
            or not np.array_equal(reference.origin, reference.dsm_origin)
            or not np.array_equal(reference.resolution, reference.dsm_resolution)):
        raise ValueError("RGB and DSM must align")
    return reference, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("renderer", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--center", nargs=2, type=float, default=(0., 0.))
    parser.add_argument("--altitude", type=float, default=65.)
    parser.add_argument("--span", type=float, default=120.)
    parser.add_argument("--resolution", type=float, default=.1)
    args = parser.parse_args()
    pose = (*args.center, args.altitude)
    with open_renderer(args.renderer, args.output / "unity.log", pose, width=1280, height=960) as renderer:
        result = build_reference(renderer, args.output, center=args.center, altitude=args.altitude,
                                 span=args.span, resolution=args.resolution,
                                 renderer_sha256=file_hash(args.renderer))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

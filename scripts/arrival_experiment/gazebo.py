"""Render the arrival experiment with Gazebo Harmonic's headless RGB-D camera."""

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
from shutil import copyfileobj
import signal
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic
from uuid import uuid4
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from .gazebo_world import fuel_model_uri, make_baylands, make_world
from .scene import (
    GAZEBO_BAYLANDS, GAZEBO_RELEASE, GAZEBO_SCENE, RendererStartupError, build_reference,
    points_from_depth, read_reference,
)


WORKER = Path(__file__).with_name("gazebo_transport.py")
GROUND_ASSETS = ("terrain.obj", "terrain.png")
MODES = ("egl", "software")
SCENES = {"woodland": GAZEBO_SCENE, "baylands": GAZEBO_BAYLANDS}


def scene_key(world):
    name = ET.parse(world).find("./world").get("name")
    key = "woodland" if name == "arrival" else name
    if key not in SCENES:
        raise ValueError(f"Unknown arrival Gazebo world {name!r}")
    return key


def renderer_fingerprint(world):
    fingerprint = hashlib.sha256()
    world = Path(world)
    assets = [world.with_name(name) for name in GROUND_ASSETS] if scene_key(world) == "woodland" else []
    for path in (world, *assets, Path(__file__), WORKER):
        fingerprint.update(hashlib.sha256(path.read_bytes()).digest())
    return fingerprint.hexdigest()


def write_camera_world(world, path, pose, width, height, tilt, depth_far=100.):
    tree = ET.parse(world)
    model_world = tree.find("./world")
    if model_world.get("name") == "baylands":
        # Keep the original world geometry and model poses, adding the systems
        # required by the RGB-D transport. The bridge uses a fixed namespace.
        for filename, name in (("user-commands", "UserCommands"), ("physics", "Physics"),
                               ("scene-broadcaster", "SceneBroadcaster"), ("sensors", "Sensors")):
            plugin = model_world.find(f"./plugin[@name='gz::sim::systems::{name}']")
            if plugin is None:
                plugin = ET.SubElement(model_world, "plugin", filename=f"gz-sim-{filename}-system",
                                       name=f"gz::sim::systems::{name}")
            if name == "Sensors":
                engine = plugin.find("render_engine")
                if engine is None:
                    engine = ET.SubElement(plugin, "render_engine")
                engine.text = "ogre2"
        model_world.set("name", "arrival")
    else:
        for tag in (".//mesh/uri", ".//albedo_map"):
            for element in tree.findall(tag):
                element.text = Path(world).with_name(element.text).resolve(strict=True).as_uri()
    hfov = np.deg2rad(74)
    focal = width / (2 * np.tan(hfov / 2))
    cx, cy = (width - 1) / 2, (height - 1) / 2
    K = np.array([[focal, 0, cx], [0, focal, cy], [0, 0, 1]])
    # Gazebo looks along +X. The optical right axis (-Y) maps to east.
    # Reducing pitch tilts this nadir camera about the resulting ENU east axis.
    pitch, yaw = np.pi / 2 - np.deg2rad(tilt), np.pi / 2
    camera = ET.fromstring(f"""<model name="arrival_camera">
      <static>true</static><pose>{pose[0]} {pose[1]} {pose[2]} 0 0 0</pose>
      <link name="body"><sensor name="arrival_rgbd" type="rgbd_camera">
        <pose>0 0 0 0 {pitch:.16g} {yaw:.16g}</pose>
        <always_on>true</always_on><update_rate>20</update_rate><topic>/arrival/rgbd</topic>
        <camera>
          <horizontal_fov>{hfov:.16g}</horizontal_fov>
          <image><width>{width}</width><height>{height}</height><format>R8G8B8</format></image>
          <clip><near>0.01</near><far>{depth_far:.8g}</far></clip>
          <lens><intrinsics><fx>{focal:.16g}</fx><fy>{focal:.16g}</fy>
            <cx>{cx}</cx><cy>{cy}</cy><s>0</s>
          </intrinsics></lens>
        </camera>
      </sensor></link>
    </model>""")
    model_world.append(camera)
    tree.write(path, encoding="utf-8", xml_declaration=True)
    return K


class GazeboRenderer:
    def __init__(self, worker, width, height, K, log):
        self.worker, self.log = worker, log
        self.width, self.height, self.K = width, height, K

    def capture(self, pose, timeout=30):
        request = json.dumps({"pose": list(map(float, pose)), "timeout": timeout})
        try:
            self.worker.stdin.write(request.encode("ascii") + b"\n")
            self.worker.stdin.flush()
            header = self.worker.stdout.readline()
        except BrokenPipeError as error:
            raise RuntimeError(f"Gazebo transport stopped. See {self.log}") from error
        if not header:
            raise RuntimeError(f"Gazebo returned no camera frame. See {self.log}")
        width, height, calibration, rgb_size, depth_size = json.loads(header)
        shape = (self.height, self.width)
        if (height, width) != shape or (rgb_size, depth_size) != (width * height * 3, width * height * 4):
            raise RuntimeError(f"Unexpected Gazebo camera dimensions. See {self.log}")
        if len(calibration) != 9 or not np.allclose(np.reshape(calibration, (3, 3)), self.K, atol=1e-4):
            raise RuntimeError(f"Gazebo did not apply the requested camera intrinsics: {calibration}")
        rgb = self.worker.stdout.read(rgb_size)
        depth = self.worker.stdout.read(depth_size)
        if len(rgb) != rgb_size or len(depth) != depth_size:
            raise RuntimeError(f"Gazebo camera data ended early. See {self.log}")
        return np.frombuffer(rgb, np.uint8).reshape(*shape, 3), np.frombuffer(depth, "<f4").reshape(shape)


def stop(process):
    if process is None or process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=5)
    except ProcessLookupError:
        process.wait()
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()


@contextmanager
def open_gazebo(world, log, pose, *, width=1280, height=960, tilt=0., graphics_mode="egl",
                depth_far=100.):
    world, log = Path(world).resolve(strict=True), Path(log).resolve()
    if graphics_mode not in MODES:
        raise ValueError(f"Unknown Gazebo rendering mode {graphics_mode}")
    if scene_key(world) == "baylands":
        for uri in ET.parse(world).findall("./world/include/uri"):
            fuel_model_uri(uri.text.strip())
    log.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, GZ_PARTITION=f"arrival_{uuid4().hex}", GZ_IP="127.0.0.1")
    # No X display is required. Mesa is a fallback for the camera only.
    env.pop("DISPLAY", None)
    if graphics_mode == "software":
        env.update(LIBGL_ALWAYS_SOFTWARE="true", GALLIUM_DRIVER="llvmpipe",
                   __EGL_VENDOR_LIBRARY_FILENAMES="/usr/share/glvnd/egl_vendor.d/50_mesa.json")
    with TemporaryDirectory(prefix="arrival-gazebo-") as directory:
        directory = Path(directory)
        runtime_world = directory / "arrival.sdf"
        K = write_camera_world(world, runtime_world, pose, width, height, tilt, depth_far)
        server = worker = None
        local_log = directory / "gazebo.log"
        try:
            with local_log.open("wb") as console:
                try:
                    server = subprocess.Popen(["gz", "sim", "-s", "-v", "4", "--headless-rendering",
                                               str(runtime_world)], env=env, cwd=directory, stdout=console,
                                              stderr=subprocess.STDOUT, start_new_session=True)
                    system_python = env.get("ARRIVAL_GAZEBO_PYTHON", "/usr/bin/python3")
                    worker = subprocess.Popen([system_python, "-I", str(WORKER), str(server.pid)], env=env,
                                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=console,
                                              start_new_session=True)
                    renderer = GazeboRenderer(worker, width, height, K, log)
                    renderer.capture(pose, timeout=35)
                except (OSError, RuntimeError, TimeoutError) as error:
                    raise RendererStartupError(f"Gazebo {graphics_mode}: {error} ({log})") from error
                yield renderer
        finally:
            try:
                stop(worker)
                if worker:
                    worker.stdin.close()
                    worker.stdout.close()
            finally:
                stop(server)
                if local_log.is_file():
                    # Append resumed sessions and include the worker diagnostics.
                    with local_log.open("rb") as source, log.open("ab") as destination:
                        copyfileobj(source, destination)


def capture_map(world, output, *, center, altitude, span, resolution, graphics_mode, probe=False):
    scene = SCENES[scene_key(world)]
    fingerprint = renderer_fingerprint(world)
    reference_path = output / "reference.json"
    if not probe and reference_path.is_file():
        reference, metadata = read_reference(reference_path)
        expected_side = round(span / resolution)
        if (metadata["scene"] != scene or metadata["renderer_sha256"] != fingerprint
                or (graphics_mode != "auto" and metadata["graphics_mode"] != graphics_mode)
                or reference.dsm.shape != (expected_side, expected_side)
                or not np.allclose(reference.resolution, resolution)
                or not np.allclose(metadata["mapping_poses"][4], (*center, altitude))):
            raise ValueError("Gazebo inputs changed. Choose a new run directory.")
        return metadata
    modes = MODES if graphics_mode == "auto" else (graphics_mode,)
    errors = []
    pose = (*center, altitude)
    for mode in modes:
        log = output / "startup" / mode / "gazebo.log"
        print(f"Gazebo Harmonic camera mode: {mode}", flush=True)
        try:
            with open_gazebo(world, log, pose, width=320 if probe else 1280,
                             height=240 if probe else 960, graphics_mode=mode) as renderer:
                if not probe:
                    return build_reference(renderer, output, center=center, altitude=altitude,
                                           span=span, resolution=resolution, renderer_sha256=fingerprint,
                                           graphics_mode=mode, scene=scene, renderer_release=GAZEBO_RELEASE)
                started = monotonic()
                rgb, depth = renderer.capture(pose)
                second, _ = renderer.capture((center[0] + 9, center[1] + 5, altitude))
                _, valid = points_from_depth(depth, renderer.K, pose)
                contrast = float(rgb.reshape(-1, 3).std(axis=0).max())
                change = float(np.abs(rgb.astype(np.int16) - second).mean())
                if valid.mean() < .5 or contrast < 5 or change < 1:
                    raise RendererStartupError(f"Gazebo probe has insufficient valid depth, contrast or motion ({log})")
                if not cv2.imwrite(str(output / "probe_rgb.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
                    raise OSError("Could not save the Gazebo probe image")
                np.save(output / "probe_depth.npy", depth)
                return dict(graphics_mode=mode, depth_coverage=float(valid.mean()), rgb_contrast=contrast,
                            rgb_change=change, capture_seconds=monotonic() - started)
        except RendererStartupError as error:
            errors.append(str(error))
            print(error, flush=True)
    raise RendererStartupError("No requested Gazebo rendering mode succeeded:\n" + "\n".join(errors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("world", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--center", nargs=2, type=float, default=(0., 0.))
    parser.add_argument("--altitude", type=float, default=65.)
    parser.add_argument("--span", type=float, default=120.)
    parser.add_argument("--resolution", type=float, default=.1)
    parser.add_argument("--graphics", choices=("auto", *MODES), default="auto")
    parser.add_argument("--scene", choices=SCENES, help="Select the generated woodland or the ready PX4 world")
    parser.add_argument("--probe", action="store_true")
    args = parser.parse_args()
    if not args.world.exists():
        if args.world.name != "world.sdf":
            parser.error("The generated world must be named world.sdf")
        if args.scene == "baylands":
            make_baylands(args.world)
        else:
            make_world(args.world.parent)
    if args.scene and scene_key(args.world) != args.scene:
        parser.error("The existing world belongs to a different scene. Use a separate output directory.")
    result = capture_map(args.world, args.output, center=args.center, altitude=args.altitude,
                         span=args.span, resolution=args.resolution, graphics_mode=args.graphics,
                         probe=args.probe)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()


"""Closed-loop arrival pilot and resumable sensor series."""

import argparse
from contextlib import contextmanager, suppress
import math
import os
from pathlib import Path
import select
import subprocess
from time import monotonic

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from shapely import LineString, distance, points

from scripts.correction_models.environment import verify_cuda_matmul
from scripts.planning_core.search import time_only_astar
from scripts.visibility_localization.backend import AnyVisLocBackend, localize
from scripts.visibility_localization.core import Prior, defaults, digest, file_hash, stable_seed

from .planning import PERIOD, SIGMA_FLOOR, SceneGrid, read_json, save_json, task_candidates
from .scene import GAZEBO_SCENES, SENSOR_CAMERA_TO_ENU, SENSOR_TILT_DEG, open_renderer, read_reference


CAMERA_HZ = 10
IMU_HZ = 100
TRIALS = 100
EXTERNAL_CONDITIONS = dict(gyro_noise_rad_s=.002, accelerometer_noise_m_s2=.025,
                           gyro_bias_rad_s=.0008, accelerometer_bias_m_s2=.015,
                           horizontal_disturbance_m_s2=.04)


class OpenVins:
    def __init__(self, process, start, K, image_shape, camera_to_enu=SENSOR_CAMERA_TO_ENU):
        self.process = process
        self.camera_to_enu = camera_to_enu
        h, w = image_shape
        qx, _, _, qw = Rotation.from_matrix(camera_to_enu).as_quat()
        parameters = [w, h, K[0, 0], K[1, 1], K[0, 2], K[1, 2], qx, qw, 1., *start]
        self.process.stdin.write((" ".join(map(str, parameters)) + "\n").encode())

    def estimate(self, time, rgb, imu):
        if (not np.isclose(imu[-1, 0], time, atol=1e-10, rtol=0)
                or not np.allclose(np.diff(imu[:, 0]), 1 / IMU_HZ)):
            raise ValueError("Camera and IMU clocks disagree")
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        lines = [f"{time:.9f} {len(imu)}", *(" ".join(map(str, row)) for row in imu)]
        self.process.stdin.write(("\n".join(lines) + "\n").encode())
        self.process.stdin.write(gray.tobytes())
        self.process.stdin.flush()
        if not select.select([self.process.stdout], [], [], 30)[0]:
            raise TimeoutError("OpenVINS timed out. See the per-flight log.")
        response = self.process.stdout.readline()
        if not response:
            raise EOFError("OpenVINS closed its response stream")
        state = np.asarray([float(v) for v in response.split()])
        if state.shape != (9,) or not np.isfinite(state).all():
            raise ValueError("Malformed OpenVINS response")
        if abs(state[0] - time) > 1e-6 or np.linalg.norm(state[4:8]) < .9:
            return None
        camera = Rotation.from_quat(state[4:8]).as_matrix() @ self.camera_to_enu
        return state[1:4], camera, int(state[8])


@contextmanager
def open_vins(executable, log, start, renderer, *, feature_max_depth_m=None):
    env = os.environ.copy()
    if feature_max_depth_m is not None:
        env["ARRIVAL_VIO_FEATURE_DEPTH_M"] = str(feature_max_depth_m)
    with log.open("wb") as errors:
        process = subprocess.Popen([str(executable.resolve(strict=True))], stdin=subprocess.PIPE,
                                   stdout=subprocess.PIPE, stderr=errors, env=env)
        try:
            yield OpenVins(process, start, renderer.K, (renderer.height, renderer.width),
                           getattr(renderer, "camera_to_enu", SENSOR_CAMERA_TO_ENU))
        except (BrokenPipeError, EOFError) as error:
            try:
                status = f"exit code {process.wait(timeout=1)}"
            except subprocess.TimeoutExpired:
                status = "process still running"
            with log.open("rb") as report:
                report.seek(max(0, log.stat().st_size - 4000))
                details = report.read().decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"OpenVINS connection closed ({status}). Log: {log}\n{details}") from error
        finally:
            with suppress(BrokenPipeError):
                process.stdin.close()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            process.stdout.close()


def simulate_flight(route, altitude, trial, renderer, vins, correct, *, depth_limit=99.5,
                    frame_prefix=None):
    """Kinematic plant with bounded horizontal acceleration and level attitude."""
    start_wall = monotonic()
    path = np.asarray(route["xy"], dtype=float)
    breaks = np.r_[0., np.cumsum(route["durations_s"])]
    velocities = np.diff(path, axis=0) / np.diff(breaks)[:, None]
    position = np.r_[path[0], altitude]
    estimate = position.copy()
    velocity = np.zeros(2)
    offset = np.zeros(2)
    track, corrections = [position.copy()], []
    seed = stable_seed(route["task"], trial, "external_conditions")
    rng = np.random.default_rng(seed)
    conditions = EXTERNAL_CONDITIONS
    gyro_bias = rng.normal(0, conditions["gyro_bias_rad_s"], 3)
    acc_bias = rng.normal(0, conditions["accelerometer_bias_m_s2"], 3)
    physical_input = rng.normal(0, conditions["horizontal_disturbance_m_s2"], 2)
    imu_per_frame = IMU_HZ // CAMERA_HZ
    previous_imu = 1 - 1 / IMU_HZ
    last_visual_update = 0
    visual_frames = 0
    status = "completed"
    loss_reason = None
    period_frames = round(route["period_s"] * CAMERA_HZ)
    frames = math.ceil(breaks[-1] * CAMERA_HZ)
    for frame in range(1, frames + 1):
        t = (frame - 1) / CAMERA_HZ
        segment = np.searchsorted(breaks[1:], t, side="right")
        nominal = path[segment] + velocities[segment] * (t - breaks[segment])
        trim = (nominal - estimate[:2]) / 2
        trim *= min(1., 2. / max(np.linalg.norm(trim), 1e-10))
        acceleration = (velocities[segment] + trim - velocity) / .3
        acceleration *= min(1., 4. / max(np.linalg.norm(acceleration), 1e-10))
        acceleration += physical_input
        dt = 1 / CAMERA_HZ
        position[:2] += velocity * dt + .5 * acceleration * dt**2
        velocity += acceleration * dt
        imu_ticks = np.arange((frame-1)*imu_per_frame + 1, frame*imu_per_frame + 1)
        gyro = rng.normal(0, conditions["gyro_noise_rad_s"], (imu_per_frame, 3)) + gyro_bias
        acc = (rng.normal(0, conditions["accelerometer_noise_m_s2"], (imu_per_frame, 3))
               + acc_bias + np.r_[acceleration, 9.81])
        imu = np.column_stack([1 + imu_ticks / IMU_HZ, gyro, acc])
        if frame == 1:
            initial_imu = imu[0].copy()
            initial_imu[0] = 1.
            imu = np.vstack([initial_imu, imu])
        if not np.isclose(imu[0, 0] - previous_imu, 1 / IMU_HZ):
            raise RuntimeError("Discontinuity in the simulated IMU clock")
        previous_imu = imu[-1, 0]
        rgb, depth = renderer.capture(position)
        if frame == 1 and frame_prefix is not None:
            save_sensor_frame(frame_prefix, "start", rgb)
        track.append(position.copy())
        state = vins.estimate(1 + frame/CAMERA_HZ, rgb, imu)
        valid_depth = np.isfinite(depth) & (depth > .01) & (depth < depth_limit)
        if state is None or not valid_depth.any():
            status = "navigation_lost"
            loss_reason = "invalid_openvins_state" if state is None else "no_valid_depth"
            break
        vio, rotation, features = state
        if features:
            last_visual_update = frame
            visual_frames += 1
        if frame - last_visual_update > 5 * CAMERA_HZ:
            status = "navigation_lost"
            loss_reason = "msckf_update_timeout"
            break
        estimate = vio + np.r_[offset, 0.]
        if frame % period_frames == 0 and frame / CAMERA_HZ <= breaks[-1] + 1e-9:
            event = frame // period_frames
            sigma = route["sigma_by_event_m"].get(str(event))
            if sigma is None:
                continue
            prior = Prior(estimate.copy(), rotation, max(SIGMA_FLOOR, sigma), 5., 2., 5.)
            fix = correct(rgb, prior, stable_seed(route["task"], trial, event, "localization"))
            corrections.append(dict(event=event, t_s=frame/CAMERA_HZ,
                                    accepted=fix["accepted"], reason=fix["rejection_reason"],
                                    inliers=fix["inliers"], wall_seconds=fix["total_s"]))
            if fix["accepted"]:
                estimate[:2] = np.asarray(fix["pred_xyz_enu"])[:2]
                offset = estimate[:2] - vio[:2]

    if frame_prefix is not None and len(track) > 1:
        save_sensor_frame(frame_prefix, "last", rgb)
    samples = np.asarray(track)
    max_deviation = float(np.max(distance(points(samples[:, :2]), LineString(path))))
    final_distance = float(np.linalg.norm(position[:2]-path[-1])) if status == "completed" else None
    return dict(trial=trial, condition_seed=seed, status=status, terminal_distance_m=final_distance,
                loss_reason=loss_reason, last_msckf_update_s=last_visual_update / CAMERA_HZ if visual_frames else None,
                last_frame_valid_depth_fraction=float(valid_depth.mean()) if len(track) > 1 else None,
                arrival_by_radius={str(r): final_distance is not None and final_distance <= r for r in (5, 10)},
                maximum_deviation_m=max_deviation, wall_seconds=monotonic()-start_wall,
                flight_seconds=(len(samples)-1)/CAMERA_HZ, camera_frames=len(samples)-1,
                imu_rate_hz=IMU_HZ, visual_update_frames=visual_frames,
                corrections=corrections, track_xyz_m=samples.tolist())


def save_sensor_frame(prefix, label, rgb):
    path = prefix.with_name(f"{prefix.name}_{label}_rgb.png")
    if not cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
        raise OSError(f"Could not save {path}")


def run_trial(route, altitude, trial, renderer, vins_path, correct, directory, *, depth_limit=99.5,
              save_frames=False, feature_max_depth_m=None):
    directory.mkdir(parents=True, exist_ok=True)
    with open_vins(vins_path, directory / f"{trial:03}.log", (*route["xy"][0], altitude), renderer,
                   feature_max_depth_m=feature_max_depth_m) as vins:
        result = simulate_flight(route, altitude, trial, renderer, vins, correct, depth_limit=depth_limit,
                                 frame_prefix=directory / f"{trial:03}" if save_frames else None)
    save_json(directory / f"{trial:03}.json", result)
    return result


def pilot_route(reference, *, open_endpoints=False):
    grid = SceneGrid(reference)
    allowed = grid.open_endpoints() if open_endpoints else grid.covered
    for start, goal in task_candidates(grid, wide=open_endpoints):
        if not all(allowed[y, x] for x, y in (start, goal)):
            continue
        graph = grid.graph(start, goal, 5)
        edges = time_only_astar(graph, None, threshold=0, deadline=np.inf).route
        if edges is not None and sum(edge.duration for edge in edges) >= 2*PERIOD:
            events = range(1, int(sum(edge.duration for edge in edges) // PERIOD) + 1)
            return (dict(task="pilot", xy=graph.points(edges).tolist(), durations_s=[e.duration for e in edges],
                         period_s=PERIOD, sigma_by_event_m={str(e): 10. for e in events}), grid.altitude)
    raise ValueError("No pilot path reaches two scheduled corrections inside the mapped area")


def run_sensor(reference_path, renderer_path, vins_path, upstream, checkpoint, output, planning_path,
               max_trials=None):
    reference, meta = read_reference(reference_path)
    renderer_factory, log_name = open_renderer, "unity.log"
    if meta["scene"] in GAZEBO_SCENES:
        from .gazebo import open_gazebo, renderer_fingerprint

        renderer_factory, log_name = open_gazebo, "gazebo.log"
        renderer_hash = renderer_fingerprint(renderer_path)
    else:
        renderer_hash = file_hash(renderer_path)
    if renderer_hash != meta["renderer_sha256"]:
        raise ValueError("Sensor renderer must match the renderer used for the reference")
    pilot = planning_path is None
    manifest_path = output / "sensor.json"
    previous = read_json(manifest_path) if manifest_path.exists() else None
    if pilot:
        open_endpoints = previous.get("open_endpoints", False) if previous else meta["scene"] in GAZEBO_SCENES
        route, altitude = pilot_route(reference, open_endpoints=open_endpoints)
        routes = {digest(route): route}
    else:
        campaign = read_json(planning_path / "planning.json")
        if campaign["task_set"]["reference"] != reference.identity:
            raise ValueError("Planning and sensor references differ")
        from .report import load_cases

        ids = {case["route_id"] for case in load_cases(planning_path) if case["route_id"]}
        routes = {route_id: read_json(planning_path / "routes" / f"{route_id}.json") for route_id in sorted(ids)}
        if any(digest(route) != route_id for route_id, route in routes.items()):
            raise ValueError("A frozen route or correction policy has changed")
        altitude = campaign["task_set"]["altitude_m"]
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    config = dict(defaults(), matching_method="Roma", map_alignment="prior_yaw", reference_mode="aerial")
    output.mkdir(parents=True, exist_ok=True)
    manifest = dict(reference=reference.identity, renderer=renderer_hash, openvins_runner=file_hash(vins_path),
                    openvins_library=file_hash(vins_path.with_name("libov_msckf_lib.so")),
                    camp=file_hash(checkpoint), pilot=pilot, altitude_m=altitude, camera_hz=CAMERA_HZ,
                    imu_hz=IMU_HZ, conditions=EXTERNAL_CONDITIONS, tilt_deg=SENSOR_TILT_DEG,
                    sigma_floor_m=SIGMA_FLOOR, route_ids=sorted(routes), config=config)
    if pilot and open_endpoints:
        manifest["open_endpoints"] = True
    if previous and any(previous[k] != v for k, v in manifest.items()):
        raise ValueError("Sensor inputs changed. Use a new output directory.")
    jobs = [(route_id, route, trial) for route_id, route in routes.items()
            for trial in range(1, 2 if pilot else TRIALS + 1)
            if not (output / route_id / f"{trial:03}.json").exists()]
    if max_trials is not None:
        if max_trials < 1:
            raise ValueError("Batch size must be positive")
        jobs = jobs[:max_trials]
    if jobs:
        verify_cuda_matmul()
        print("CUDA preflight passed with cuSOLVER preferred.", flush=True)
        backend = AnyVisLocBackend(upstream, config, checkpoint)
        manifest["localizer"] = backend.identity
        if previous and previous.get("localizer") != backend.identity:
            raise ValueError("CAMP or RoMa state changed. Use a new output directory.")
        save_json(manifest_path, manifest)
        pose = (*jobs[0][1]["xy"][0], altitude)
        h, w = meta["image_shape"]
        with renderer_factory(renderer_path, output / log_name, pose, width=w, height=h,
                              tilt=SENSOR_TILT_DEG, graphics_mode=meta.get("graphics_mode")) as renderer:
            if not np.allclose(renderer.K, meta["K"]):
                raise ValueError("Camera calibration differs from the reference")

            def correct(rgb, prior, seed):
                return localize(backend, rgb, renderer.K, np.zeros(5), reference, prior, "prior", seed)

            for route_id, route, trial in jobs:
                result = run_trial(route, altitude, trial, renderer, vins_path, correct, output / route_id)
                print(route_id[:12], trial, result["status"], f"{result['wall_seconds']:.1f}s", flush=True)
    elif not previous:
        save_json(manifest_path, manifest)
    if pilot:
        result = read_json(output / next(iter(routes)) / "001.json")
        combined = (result["status"] == "completed" and result["visual_update_frames"] > 0
                    and any(c["accepted"] for c in result["corrections"]))
        save_json(output / "pilot_summary.json", dict(passed=combined, wall_seconds=result["wall_seconds"],
                                                      terminal_distance_m=result["terminal_distance_m"],
                                                      serial_1400_hours=result["wall_seconds"]*1400/3600 if combined else None,
                                                      corrections=result["corrections"]))
        if not combined:
            raise RuntimeError("Pilot did not complete with an accepted map correction. See pilot_summary.json.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "renderer", "openvins", "anyvisloc", "checkpoint", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--planning", type=Path, help="Use the frozen 16-case campaign instead of one pilot")
    parser.add_argument("--max-trials", type=int, help="Limit the number of unfinished trials in this session")
    a = parser.parse_args()
    run_sensor(a.reference, a.renderer, a.openvins, a.anyvisloc, a.checkpoint, a.output, a.planning,
               max_trials=a.max_trials)


if __name__ == "__main__":
    main()

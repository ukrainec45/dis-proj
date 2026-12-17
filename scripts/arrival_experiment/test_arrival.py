"""Regression checks for geometry, planning artifacts, and feedback ordering."""

from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.correction_models.contracts import CorrectionQuery
from scripts.correction_models.features import extract_features

from . import planning, scene, sensor
from .report import load_cases, report, stats


class FlatRenderer:
    width = 320
    height = 240
    K = np.array([[180., 0., 159.5], [0., 180., 119.5], [0., 0., 1.]])

    def capture(self, pose):
        depth = np.full((self.height, self.width), pose[2]-4, dtype=np.float32)
        xyz, _ = scene.points_from_depth(depth, self.K, pose)
        green = 128 + 70*np.sin(xyz[:, 0] / 4)
        blue = 128 + 70*np.cos(xyz[:, 1] / 4)
        rgb = np.column_stack([green, green, blue]).reshape(self.height, self.width, 3).astype(np.uint8)
        return rgb, depth


def test_unity_logs_are_copied_after_startup_failure(tmp_path):
    destination = tmp_path / "drive" / "unity.log"
    with pytest.raises(RuntimeError, match="startup failed"):
        with scene.local_player_logs(destination) as (player, console):
            assert player.parent != destination.parent
            player.write_bytes(b"instantiate object\n")
            console.write_bytes(b"console output\n")
            assert not destination.exists()
            raise RuntimeError("startup failed")
    assert destination.read_bytes() == b"instantiate object\n"
    assert destination.with_suffix(".console.log").read_bytes() == b"console output\n"


def test_reference_retries_renderer_startup_and_records_working_mode(tmp_path, monkeypatch):
    monkeypatch.delenv("ARRIVAL_UNITY_GRAPHICS", raising=False)
    executable = tmp_path / "renderer"
    executable.write_bytes(b"test executable")
    attempts = []

    @contextmanager
    def open_renderer(executable, log, pose, *, width, height, graphics_mode):
        attempts.append((graphics_mode, log.parent.name))
        if len(attempts) == 1:
            raise scene.RendererStartupError("default mode timed out")
        yield FlatRenderer()

    monkeypatch.setattr(scene, "open_renderer", open_renderer)
    output = tmp_path / "scene"
    metadata = scene.capture_reference(executable, output, center=(0, 0), altitude=54,
                                       span=120, resolution=.5)
    assert attempts == [("default", "default"), ("glcore-software", "glcore-software")]
    assert metadata["graphics_mode"] == "glcore-software"
    assert scene.read_reference(output / "reference.json")[1]["graphics_mode"] == "glcore-software"


def test_depth_tiles_align_in_enu(tmp_path):
    metadata = scene.build_reference(FlatRenderer(), tmp_path, center=(8, -7), altitude=54,
                                     span=120, resolution=.5, renderer_sha256="test")
    ref, _ = scene.read_reference(tmp_path / "reference.json")
    assert metadata["holdout_height_agreement"] == 1
    assert ref.heights(np.array([[8., -7.]]))[0].item() == 4
    assert scene.NADIR[:, 2].tolist() == [0, 0, -1]
    reference = planning.LocalCorrectionMap(ref)
    query = CorrectionQuery(position=[8., -7., 36.], crs=reference.crs, K=FlatRenderer.K,
                            camera_to_enu=scene.SENSOR_CAMERA_TO_ENU, dist=np.zeros(5),
                            image_shape=(240, 320), covariance_xy=np.eye(2)*25, yaw_sigma_deg=5,
                            tilt_sigma_deg=2, z_sigma_m=5, scenario="clear", map_id=reference.map_id)
    features, patch, _ = extract_features(query, reference.window(query))
    assert features["nadir_deg"] == pytest.approx(2.)
    assert features["agl_m"] == 32
    assert features["entropy_bits"] > 1
    assert patch.shape == (256, 256, 3)


def test_corrected_estimate_moves_next_render_and_imu_stays_aligned():
    route = dict(xy=[[0, 0], [3.25, 0]], durations_s=[1.3], task="test", period_s=1.,
                 sigma_by_event_m={"1": 10})

    class Sensors:
        def __init__(self):
            self.poses = []

        def capture(self, xyz):
            self.poses.append(xyz.copy())
            return np.zeros((2, 2, 3), np.uint8), np.full((2, 2), 20.)

        def estimate(self, time, rgb, imu):
            assert np.isclose(time, imu[-1, 0])
            assert np.allclose(np.diff(imu[:, 0]), .01)
            return np.array([1., 0., 25.]), scene.NADIR, 4

    def run(accepted):
        channels = Sensors()

        def fix(rgb, prior, seed):
            assert np.allclose(prior.xyz, [1., 0., 25.])
            return dict(accepted=accepted, rejection_reason="", inliers=12,
                        total_s=.01, pred_xyz_enu=[8, 0, 25])

        result = sensor.simulate_flight(route, 25., 18, channels, channels, fix)
        return np.asarray(channels.poses), result

    rejected, _ = run(False)
    accepted, result = run(True)
    assert np.array_equal(rejected[:10], accepted[:10])
    assert accepted[10, 0] < rejected[10, 0]
    assert result["status"] == "completed"
    assert result["visual_update_frames"] == 13


def test_both_radii_keep_aborts_in_denominator():
    flights = [dict(terminal_distance_m=4., maximum_deviation_m=2.)] * 95
    flights += [dict(terminal_distance_m=7., maximum_deviation_m=4.)]
    flights += [dict(terminal_distance_m=None, maximum_deviation_m=6.)] * 4
    five = stats({}, flights, 5)
    ten = stats({}, flights, 10)
    assert (five["sensor_arrivals"], ten["sensor_arrivals"]) == (95, 96)
    assert five["unfinished"] == ten["unfinished"] == 4
    assert not five["threshold_confirmed"] and ten["threshold_confirmed"]


@pytest.mark.parametrize(("depth", "state_valid", "reason", "frames"), [
    (20., True, "msckf_update_timeout", 51),
    (np.nan, True, "no_valid_depth", 1),
    (20., False, "invalid_openvins_state", 1),
])
def test_sensor_abort_reports_reason_and_preserves_actual_camera_frames(tmp_path, depth, state_valid, reason, frames):
    route = dict(xy=[[0., 0.], [60., 0.]], durations_s=[6.], task="test",
                 period_s=10, sigma_by_event_m={})

    class Sensors:
        def capture(self, xyz):
            return np.full((4, 4, 3), 30, np.uint8), np.full((4, 4), depth)

        def estimate(self, time, rgb, imu):
            return (np.array([0., 0., 25.]), scene.NADIR, 0) if state_valid else None

    channels = Sensors()
    result = sensor.simulate_flight(route, 25., 1, channels, channels, None, frame_prefix=tmp_path / "001")
    assert result["status"] == "navigation_lost"
    assert result["loss_reason"] == reason
    assert result["camera_frames"] == frames
    assert result["arrival_by_radius"]["5"] is False
    assert (tmp_path / "001_start_rgb.png").is_file()
    assert (tmp_path / "001_last_rgb.png").is_file()


def test_planning_matrix_deduplicates_and_report_writes_three_figures(tmp_path, monkeypatch):
    ref_path = tmp_path / "scene/reference.json"
    scene.build_reference(FlatRenderer(), ref_path.parent, center=(0, 0), altitude=54,
                          span=120, resolution=.5, renderer_sha256="test")
    ref, _ = scene.read_reference(ref_path)
    grid = planning.SceneGrid(ref)
    endpoints = {"task1": ((5, 5), (14, 5)), "task2": ((5, 10), (14, 10))}
    tasks = {}
    for task, (start, goal) in endpoints.items():
        tasks[task] = dict(start=start, goal=goal, fastest=dict(xy=[grid.xy(start), grid.xy(goal)]))
    task_path = tmp_path / "tasks.json"
    planning.save_json(task_path, dict(reference=ref.identity, altitude_m=grid.altitude, tasks=tasks))
    segments = tmp_path / "segments.csv"
    segments.write_text("visual_regime,start_mode,end_mode,duration_s,split,dx,dy\n"
                        "nominal_test,vio_operational,vio_operational,2,fit,0,0\n"
                        "nominal_test,vio_operational,vio_operational,2,validation,0,0\n")

    class Correction:
        model_id = "test"
        _lookup = SimpleNamespace(cache_clear=lambda: None)

        def __init__(self, *args, **kwargs):
            pass

        def __call__(self, *args):
            return "test"

    monkeypatch.setattr(planning, "ForestCorrection", Correction)
    monkeypatch.setattr(planning, "SEARCH_SECONDS", 2)
    output = tmp_path / "planning"
    planning.run_planning(ref_path, task_path, segments, None, "test", output)
    cases = load_cases(output)
    assert len(cases) == 16
    for task in tasks:
        baselines = [c for c in cases if c["task"] == task and c["method"] == "time_only_astar"]
        assert baselines[0]["route_id"] == baselines[1]["route_id"] is not None
    report(ref_path, output, tmp_path / "unstarted", tmp_path / "article")
    assert len((tmp_path / "article/arrival.csv").read_text().splitlines()) == 17
    assert len(list((tmp_path / "article").glob("*.png"))) == 3

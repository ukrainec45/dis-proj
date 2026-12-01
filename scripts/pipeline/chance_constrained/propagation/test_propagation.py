from __future__ import annotations

import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest

from .build_model import build_propagation_model
from .config import ModePolicy, PropagationBuildConfig, RunSpec, ValidationPolicy
from .contracts import PropagationMode, PropagationQuery
from .fitting import fit_records
from .model import InsOpenVinsPropagationModel
from .openvins_adapter import ODOMETRY_FIELDS, load_munfrl_ground_truth, load_odometry_csv
from .run_log import RunLog, load_run_log, save_run_log
from .segments import SegmentRecord, classify_modes, extract_segments


MODE_POLICY = ModePolicy(.25, .6, 2.0, .6)
VALIDATION_POLICY = ValidationPolicy(.95, .9, 1, 1)


def make_log(*, blackout=False, drift_rate=.01):
    timestamps = np.arange(0.0, 12.0001, .1)
    count = len(timestamps)
    available = np.ones(count, dtype=bool)
    regime = np.full(count, "nominal_20hz", dtype="<U24")
    if blackout:
        unavailable = (timestamps >= 2.0) & (timestamps < 10.0)
        available[unavailable] = False
        regime[unavailable] = "blackout"
    accepted = available.copy()
    truth = np.column_stack([
        timestamps, np.zeros(count), np.ones(count), np.zeros(count),
        np.zeros(count),
    ])
    error_rate = np.full(count, drift_rate)
    if blackout:
        error_rate[~available] = .5
    accumulated_error = np.cumsum(error_rate) * .1
    estimated = truth.copy()
    estimated[:, 0] += accumulated_error
    estimated[:, 2] += error_rate
    covariance = np.repeat((np.eye(5) * .05)[None, :, :], count, axis=0)
    return RunLog(
        timestamp_s=timestamps,
        estimated_state=estimated,
        ground_truth_state=truth,
        reported_covariance=covariance,
        initialized=np.ones(count, dtype=bool),
        visual_update_accepted=accepted,
        tracked_feature_count=np.where(available, 80, 0),
        processing_time_ms=np.full(count, 4.0),
        visual_regime=regime,
        forced_camera_available=available,
        post_initialization_coverage=1.0,
    )


def make_config(tmp_path, runs, *, durations=(2.0,)):
    return PropagationBuildConfig(
        config_path=tmp_path / "config.json",
        model_id="test-model",
        durations_s=durations,
        quantile_levels=(.5, .9, .95),
        minimum_fit_samples=2,
        mode_policy=MODE_POLICY,
        validation=VALIDATION_POLICY,
        runs=tuple(runs),
        source_manifest_path=None,
        raw={"schema_version": 1},
    )


def test_query_rejects_invalid_covariance():
    with pytest.raises(ValueError, match="positive semidefinite"):
        PropagationQuery(2.0, np.diag([1, 1, 1, 1, -1]),
                         PropagationMode.VIO_OPERATIONAL, "nominal_20hz")


def test_run_log_round_trip_and_mode_recovery(tmp_path):
    log = make_log(blackout=True)
    path = tmp_path / "run.npz"
    save_run_log(path, log)
    loaded = load_run_log(path)
    modes = classify_modes(loaded, MODE_POLICY)
    assert loaded.post_initialization_coverage == 1.0
    assert np.all(modes[(loaded.timestamp_s >= 2) & (loaded.timestamp_s < 10)] == "ins_only")
    assert modes[np.searchsorted(loaded.timestamp_s, 10.0)] == "reinitialized"
    assert modes[-1] == "vio_operational"


def test_relative_segment_is_aligned_at_window_start(tmp_path):
    log = make_log(drift_rate=.1)
    run = RunSpec("run", "dataset", "nominal_20hz", "fit", tmp_path / "unused.npz")
    records = extract_segments(log, run, make_config(tmp_path, [run]))
    assert records
    np.testing.assert_allclose(records[0].relative_error[:2], [0.2, 0.0], atol=1e-10)
    np.testing.assert_allclose(records[0].relative_error[2:4], [0.0, 0.0], atol=1e-10)


def test_odometry_adapter_rotates_local_velocity_and_covariance(tmp_path):
    path = tmp_path / "odometry.csv"
    pose_covariance = np.eye(6).reshape(-1)
    twist_covariance = np.diag([4.0, 1.0, 9.0, 1.0, 1.0, 1.0]).reshape(-1)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=ODOMETRY_FIELDS)
        writer.writeheader()
        for timestamp in (1.0, 1.1):
            row = {
                "timestamp_s": timestamp,
                "qx": 0.0,
                "qy": 0.0,
                "qz": np.sqrt(.5),
                "qw": np.sqrt(.5),
                "px_m": 0.0,
                "py_m": 0.0,
                "pz_m": 0.0,
                "vx_mps": 1.0,
                "vy_mps": 0.0,
                "vz_mps": 0.0,
            }
            row.update({f"pose_cov_{index}": value
                        for index, value in enumerate(pose_covariance)})
            row.update({f"twist_cov_{index}": value
                        for index, value in enumerate(twist_covariance)})
            writer.writerow(row)
    _, estimated, covariance = load_odometry_csv(path)
    np.testing.assert_allclose(estimated[:, 2:4], [[0, 1], [0, 1]], atol=1e-12)
    np.testing.assert_allclose(covariance[0, 2:4, 2:4], np.diag([1, 4]), atol=1e-12)


def test_munfrl_pilot_builds_with_only_chance_constrained_uploaded(tmp_path):
    bag = tmp_path / "bag"
    bag.mkdir()
    (bag / "metadata.yaml").write_text("fixture", encoding="utf-8")
    replay = tmp_path / "capture"
    (replay / "config").mkdir(parents=True)
    (replay / "config" / "config_manifest.json").write_text(
        '{"openvins_commit": "fixture"}', encoding="utf-8")
    reference = tmp_path / "frl.csv"
    timestamps = np.arange(1401) / 10
    available = ~(((timestamps >= 15) & (timestamps < 55))
                  | ((timestamps >= 85) & (timestamps < 125)))
    drift = np.cumsum(np.where(available, .001, .02))
    with (replay / "odometry.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=ODOMETRY_FIELDS)
        writer.writeheader()
        covariance_fields = dict.fromkeys(ODOMETRY_FIELDS[11:], 0.0)
        for time, offset in zip(timestamps, drift):
            writer.writerow(dict(timestamp_s=time, px_m=2 * time + offset, py_m=0, pz_m=0,
                                 qx=0, qy=0, qz=0, qw=1, vx_mps=2, vy_mps=0, vz_mps=0,
                                 **covariance_fields))
    with reference.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("timestamp_s", "x_m", "y_m", "qx", "qy", "qz", "qw", "orientation_valid"))
        for time in timestamps[10:-10:2]:
            writer.writerow((time, 100 + 2 * time, 3, 0, 0, 0, 1, 1))
    with (replay / "frame_schedule.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("timestamp_s", "camera_available", "visual_regime"))
        for time, on in zip(timestamps, available):
            writer.writerow((time, int(on), "nominal_15hz" if on else "blackout"))
    diagnostics = np.zeros((len(timestamps), 9))
    diagnostics[:, 0] = timestamps
    diagnostics[:, -1] = available
    np.savetxt(replay / "diagnostics.csv", diagnostics, delimiter=",")

    output = tmp_path / "pilot"
    upload_root = tmp_path / "drive"
    shutil.copytree(
        Path(__file__).resolve().parents[1],
        upload_root / "scripts" / "pipeline" / "chance_constrained",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    result = subprocess.run([
        sys.executable, "-E", "-m",
        "scripts.pipeline.chance_constrained.propagation.build_munfrl_pilot",
        "--bag", str(bag), "--reference", str(reference), "--replay-dir", str(replay),
        "--output-dir", str(output),
    ], cwd=upload_root, check=True, capture_output=True, text=True)
    summary = json.loads(result.stdout)
    fit = load_run_log(output / "run_logs" / "bell412_fit.npz")
    validation = load_run_log(output / "run_logs" / "bell412_validation.npz")
    assert fit.timestamp_s[0] == 1
    assert fit.timestamp_s[-1] < 70 == validation.timestamp_s[0]
    assert validation.timestamp_s[-1] == 139
    np.testing.assert_allclose(fit.ground_truth_state[:, 2], 2)
    assert summary["validation"]["quality_checks"]["passed"]
    assert len(summary["validation_dataset_overlap"]) == 1
    assert (output / "ins_openvins_model.npz").is_file()


def test_munfrl_reference_requires_orientation(tmp_path):
    path = tmp_path / "position_only.csv"
    path.write_text("timestamp_s,x_m,y_m,qx,qy,qz,qw,orientation_valid\n"
                    "10,0,0,0,0,0,1,0\n11,1,0,0,0,0,1,0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="position-only"):
        load_munfrl_ground_truth(path)


def test_fitted_model_propagates_incoming_covariance(tmp_path):
    runs = [RunSpec("run", "dataset", "nominal_20hz", "fit", tmp_path / "unused")]
    config = make_config(tmp_path, runs, durations=(2.0, 5.0))
    records = []
    for duration in config.durations_s:
        for index in range(4):
            records.append(SegmentRecord(
                run_id="run", dataset_id="dataset", split="fit",
                visual_regime="nominal_20hz", duration_s=duration,
                start_timestamp_s=index * duration,
                end_timestamp_s=(index + 1) * duration,
                start_mode="vio_operational", end_mode="vio_operational",
                relative_error=np.asarray([.01 * index, 0, 0, 0, 0]),
                reported_covariance=np.eye(5), mean_processing_time_ms=1.0,
                minimum_tracked_features=20,
            ))
    arrays = fit_records(records, config)
    arrays["model_id"] = np.asarray("test-model")
    arrays["validation_passed"] = np.asarray(True)
    model = InsOpenVinsPropagationModel(arrays)
    incoming = np.eye(5) * .1
    outcome = model.propagate(PropagationQuery(
        3.5, incoming, "vio_operational", "nominal_20hz"))
    assert outcome.outgoing_covariance[0, 0] > incoming[0, 0]
    assert np.isclose(sum(outcome.outgoing_mode_probabilities.values()), 1.0)


def test_build_pipeline_is_deterministic_and_passes_fixture_checks(tmp_path, monkeypatch):
    run_definitions = [
        ("fit_nominal", "V2_01_easy", "nominal_20hz", "fit", False),
        ("fit_blackout", "V2_02_medium", "nominal_20hz", "fit", True),
        ("validation_nominal", "V2_03_difficult", "nominal_20hz", "validation", False),
        ("validation_blackout", "V2_03_difficult", "nominal_20hz", "validation", True),
    ]
    runs = []
    for run_id, dataset, regime, split, blackout in run_definitions:
        path = tmp_path / f"{run_id}.npz"
        save_run_log(path, make_log(blackout=blackout))
        path.with_suffix(".manifest.json").write_text(json.dumps({
            "format_version": 1,
            "artifact": path.name,
            "source_fingerprints": {
                "odometry": {}, "diagnostics": {}, "ground_truth": {},
                "frame_schedule": {},
            },
        }), encoding="utf-8")
        runs.append({
            "id": run_id, "dataset_id": dataset, "visual_regime": regime,
            "split": split, "run_log": str(path),
        })
    source_manifest = tmp_path / "source_manifest.json"
    source_manifest.write_text(json.dumps({
        "format_version": 1,
        "datasets": {
            "V2_01_easy": {}, "V2_02_medium": {}, "V2_03_difficult": {},
        },
    }), encoding="utf-8")
    config = {
        "schema_version": 1,
        "model": {
            "id": "fixture-only", "durations_s": [2],
            "quantile_levels": [.5, .9, .95], "minimum_fit_samples": 2,
        },
        "mode_policy": {
            "accepted_update_timeout_s": .25,
            "degraded_update_timeout_s": .6,
            "recovery_duration_s": 2,
            "maximum_recovery_gap_s": .6,
        },
        "validation": {
            "confidence": .95, "minimum_coverage": .7,
            "minimum_group_samples": 1, "minimum_evaluable_groups": 1,
        },
        "provenance": {
            "openvins_version": "fixture",
            "openvins_commit": "fixture",
            "source_manifest": str(source_manifest),
        },
        "runs": runs,
    }
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    _, summary = build_propagation_model(config_path, tmp_path / "first")
    build_propagation_model(config_path, tmp_path / "second")
    assert summary["validation"]["passed"]
    assert (tmp_path / "first" / "segments.csv").read_bytes() == (
        tmp_path / "second" / "segments.csv").read_bytes()
    assert json.loads((tmp_path / "first" / "manifest.json").read_text()) == json.loads(
        (tmp_path / "second" / "manifest.json").read_text())
    InsOpenVinsPropagationModel.load(tmp_path / "first" / "ins_openvins_model.npz")

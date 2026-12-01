"""Build a chronological, single-flight MUN-FRL Bell 412 propagation pilot."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from .artifacts import atomic_json
from .build_model import build_propagation_model
from .openvins_adapter import convert_openvins_run
from .ubuntu.create_source_manifest import fingerprint


DATASET_ID = "munfrl_bell412_dataset1_benchmarking_sample"
NOMINAL_REGIME = "nominal_15hz"


def build_munfrl_pilot(*, bag, reference, replay_dir, output_dir):
    bag, reference, replay_dir, output_dir = (
        Path(path).expanduser().resolve() for path in (bag, reference, replay_dir, output_dir)
    )
    config_manifest = replay_dir / "config" / "config_manifest.json"
    replay_config = json.loads(config_manifest.read_text(encoding="utf-8"))
    schedule = replay_dir / "frame_schedule.csv"
    with schedule.open(newline="", encoding="utf-8") as stream:
        timestamps = [float(row["timestamp_s"]) for row in csv.DictReader(stream)]
    if len(timestamps) < 2 or timestamps[-1] <= timestamps[0]:
        raise ValueError("frame schedule must span a positive time interval")
    split_timestamp = timestamps[0] + (timestamps[-1] - timestamps[0]) / 2

    source_manifest = {
        "format_version": 1,
        "datasets": {DATASET_ID: {"ros2_bag": fingerprint(bag),
                                  "ground_truth": fingerprint(reference)}},
        "openvins_config_manifests": [fingerprint(config_manifest)],
    }
    output_dir.mkdir(parents=True, exist_ok=False)
    source_path = output_dir / "source_manifest.json"
    atomic_json(source_path, source_manifest)

    runs = []
    for split, bounds in (("fit", {"end_timestamp": split_timestamp}),
                          ("validation", {"start_timestamp": split_timestamp})):
        log_path = output_dir / "run_logs" / f"bell412_{split}.npz"
        convert_openvins_run(
            odometry_csv=replay_dir / "odometry.csv",
            diagnostics_csv=replay_dir / "diagnostics.csv",
            ground_truth_csv=reference,
            frame_schedule_csv=schedule,
            output_path=log_path,
            reference_format="munfrl",
            **bounds,
        )
        runs.append({"id": log_path.stem, "dataset_id": DATASET_ID,
                     "visual_regime": NOMINAL_REGIME, "split": split,
                     "run_log": log_path.relative_to(output_dir).as_posix()})

    config = {
        "schema_version": 1,
        "model": {"id": "openvins-v2.7-munfrl-bell412-pilot-v1",
                  "durations_s": [2, 5, 10], "quantile_levels": [.5, .9, .95, .99],
                  "minimum_fit_samples": 3},
        "mode_policy": {"accepted_update_timeout_s": .25, "degraded_update_timeout_s": .6,
                        "recovery_duration_s": 2, "maximum_recovery_gap_s": .6},
        "validation": {"confidence": .95, "minimum_coverage": .9,
                       "minimum_group_samples": 3, "minimum_evaluable_groups": 3},
        "provenance": {
            "openvins_version": "v2.7",
            "openvins_commit": replay_config["openvins_commit"],
            "source_manifest": source_path.name,
            "validation_scope": "nonoverlapping_time_intervals_of_one_flight",
            "split_timestamp_s": split_timestamp,
        },
        "runs": runs,
    }
    config_path = output_dir / "config.json"
    atomic_json(config_path, config)
    _, summary = build_propagation_model(config_path, output_dir)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bag", required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--replay-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)
    summary = build_munfrl_pilot(bag=args.bag, reference=args.reference,
                                 replay_dir=args.replay_dir, output_dir=args.output_dir)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

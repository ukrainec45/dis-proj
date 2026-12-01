#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 8 ]]; then
  echo "usage: $0 REPO OPENVINS_ROOT ROS2_BAG OUTPUT_ROOT RUN_ID STRIDE BASE_REGIME BLACKOUT_JSON"
  echo 'BLACKOUT_JSON example: {"starts":[60,120,180],"durations":[2,5,10]}'
  exit 2
fi

repo=$(realpath "$1")
openvins_root=$(realpath "$2")
bag=$(realpath "$3")
output_root=$(realpath -m "$4")
run_id=$5
stride=$6
base_regime=$7
blackout_json=$8
ros_python=${OPENVINS_ROS_PYTHON:-python3}
ros_cli=(ros2)
if [[ -n "${OPENVINS_ROS_PYTHON:-}" ]]; then
  ros_cli=("$ros_python" "$(command -v ros2)")
fi
run_output="$output_root/raw/$run_id"
config_output="$run_output/config"

if [[ -e "$run_output" ]]; then
  echo "refusing to overwrite $run_output" >&2
  exit 1
fi
mkdir -p "$run_output"
export ROS_LOG_DIR="$run_output/ros_log"
mkdir -p "$ROS_LOG_DIR"

starts=$("$ros_python" -c 'import json,sys; print(json.dumps(json.loads(sys.argv[1])["starts"]))' "$blackout_json")
durations=$("$ros_python" -c 'import json,sys; print(json.dumps(json.loads(sys.argv[1])["durations"]))' "$blackout_json")

"$ros_python" "$repo/scripts/pipeline/chance_constrained/propagation/ubuntu/prepare_munfrl_config.py" \
  --openvins-root "$openvins_root" \
  --config-output "$config_output" \
  --run-output "$run_output"

filter_pid=""
recorder_pid=""
openvins_pid=""
player_pid=""
progress_pid=""
cleanup() {
  local signal pid attempt alive
  local groups=("$player_pid" "$openvins_pid" "$recorder_pid" "$filter_pid")
  if [[ -n "$progress_pid" ]]; then
    kill -TERM "$progress_pid" 2>/dev/null || true
  fi
  for signal in INT TERM KILL; do
    for pid in "${groups[@]}"; do
      if [[ -n "$pid" ]]; then
        kill -s "$signal" -- "-$pid" 2>/dev/null || true
      fi
    done
    for attempt in {1..5}; do
      alive=false
      for pid in "${groups[@]}"; do
        if [[ -n "$pid" ]] && kill -0 -- "-$pid" 2>/dev/null; then
          alive=true
        fi
      done
      if [[ "$alive" == false ]]; then
        return 0
      fi
      sleep 1
    done
    echo "ROS processes still active after SIG$signal" >&2
  done
  return 1
}
trap 'cleanup || true' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

setsid "$ros_python" "$repo/scripts/pipeline/chance_constrained/propagation/ubuntu/compressed_frame_filter_node.py" \
  --ros-args \
  -r input:=/camera/image_mono_compressed/compressed \
  -r output:=/openvins/cam0_filtered \
  -p stride:="$stride" \
  -p base_regime:="$base_regime" \
  -p "blackout_starts_s:='$starts'" \
  -p "blackout_durations_s:='$durations'" \
  -p schedule_csv:="$run_output/frame_schedule.csv" \
  >"$run_output/frame_filter.log" 2>&1 &
filter_pid=$!

setsid "$ros_python" "$repo/scripts/pipeline/chance_constrained/propagation/ubuntu/odometry_recorder_node.py" \
  --ros-args \
  -r input:=/ov_msckf/odomimu \
  -p output_csv:="$run_output/odometry.csv" \
  >"$run_output/odometry_recorder.log" 2>&1 &
recorder_pid=$!

setsid "${ros_cli[@]}" launch ov_msckf subscribe.launch.py \
  config_path:="$config_output/estimator_config.yaml" \
  use_stereo:=false max_cameras:=1 save_total_state:=false rviz_enable:=false \
  >"$run_output/openvins.log" 2>&1 &
openvins_pid=$!

sleep 3
play_args=(
  "${ros_cli[@]}" bag play "$bag"
  --rate "${BAG_PLAY_RATE:-1.0}"
  --topics
  /imu/data
  /camera/image_mono_compressed/compressed
)
if [[ -n "${BAG_PLAY_DURATION_S:-}" ]]; then
  play_args+=(--playback-duration "$BAG_PLAY_DURATION_S")
fi
echo "Playing Bell 412 at ${BAG_PLAY_RATE:-1.0}x"
if [[ -n "${BAG_PLAY_TIMEOUT_S:-}" ]]; then
  play_args=(timeout --foreground --kill-after=10s "$BAG_PLAY_TIMEOUT_S" "${play_args[@]}")
fi
setsid "${play_args[@]}" &
player_pid=$!
(
  while kill -0 "$player_pid" 2>/dev/null; do
    sleep 30
    if ! kill -0 "$player_pid" 2>/dev/null; then
      break
    fi
    latest=$(tail -n 1 "$run_output/frame_schedule.csv" 2>/dev/null | cut -d, -f2 || true)
    echo "Playback active. Last camera timestamp: ${latest:-no frame yet} s from first frame"
  done
) &
progress_pid=$!
if wait "$player_pid"; then
  echo "Playback finished. Stopping ROS processes."
else
  status=$?
  echo "Bag playback exited with code $status." >&2
  exit "$status"
fi
sleep 2
cleanup
trap - EXIT INT TERM

for required in diagnostics.csv frame_schedule.csv odometry.csv; do
  if [[ ! -s "$run_output/$required" ]]; then
    echo "missing or empty replay output: $run_output/$required" >&2
    exit 1
  fi
  if [[ "$(wc -l < "$run_output/$required")" -le 1 ]]; then
    echo "replay output contains only a header: $run_output/$required" >&2
    exit 1
  fi
done
echo "$run_output"

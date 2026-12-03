#!/usr/bin/env bash
set -euo pipefail

source_dir="$(realpath "$1")"
build_dir="$(realpath -m "$2")"
runner="$(cd "$(dirname "$0")" && pwd)/openvins_runner.cpp"
compatibility_patch="$(dirname "$runner")/../pipeline/chance_constrained/propagation/ubuntu/openvins_v2.7_jazzy.patch"
if [[ "$(git -C "$source_dir" rev-parse HEAD)" != "$(git -C "$source_dir" rev-parse v2.7^{commit})" ]]; then
    echo 'Use an OpenVINS checkout at v2.7' >&2
    exit 2
fi

# Ceres 2.2 removed LocalParameterization and requires C++17. Reuse the
# existing port for its quaternion class, without the ROS-specific hunks.
if [[ -f /usr/include/ceres/version.h ]] &&
   [[ $(awk '/^#define CERES_VERSION_MINOR / {print $3}' /usr/include/ceres/version.h) -ge 2 ]]; then
    if ! git -C "$source_dir" apply --reverse --check --include='ov_init/*' "$compatibility_patch"; then
        git -C "$source_dir" apply --include='ov_init/*' "$compatibility_patch"
    fi
    sed -i 's/set(CMAKE_CXX_STANDARD 14)/set(CMAKE_CXX_STANDARD 17)/' "$source_dir/ov_msckf/CMakeLists.txt"
fi

cmake -S "$source_dir/ov_msckf" -B "$build_dir" -DENABLE_ROS=OFF \
    -DENABLE_ARUCO_TAGS=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build "$build_dir" --target ov_msckf_lib --parallel "${ARRIVAL_BUILD_JOBS:-2}"
c++ -std=c++17 -O2 -DROS_AVAILABLE=0 -DENABLE_ARUCO_TAGS=0 \
    -I "$source_dir/ov_msckf/src" -I "$source_dir/ov_core/src" -I "$source_dir/ov_init/src" \
    $(pkg-config --cflags eigen3 opencv4) "$runner" -L "$build_dir" \
    -Wl,-rpath,"$build_dir" -lov_msckf_lib $(pkg-config --libs opencv4) \
    -o "$build_dir/arrival_openvins"

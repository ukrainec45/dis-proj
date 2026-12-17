// SPDX-License-Identifier: GPL-3.0-or-later
// Synchronous, simulation-only frame input for OpenVINS v2.7.
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <unistd.h>

#include "cam/CamRadtan.h"
#include "core/VioManager.h"
#include "state/State.h"
#include "track/TrackBase.h"
#include "utils/sensor_data.h"

class ArrivalVioManager final : public ov_msckf::VioManager {
public:
  using VioManager::VioManager;

  std::size_t active_camera_tracks() {
    const auto ids = trackFEATS->get_last_ids();
    const auto camera = ids.find(0);
    return camera == ids.end() ? 0 : camera->second.size();
  }
};

int main() {
  std::unique_ptr<FILE, decltype(&std::fclose)> response(fdopen(dup(STDOUT_FILENO), "w"), &std::fclose);
  if (!response || dup2(STDERR_FILENO, STDOUT_FILENO) == -1) {
    return 1;
  }
  int width, height;
  double fx, fy, cx, cy, t0, qx, qw;
  Eigen::Vector3d start;
  if (!(std::cin >> width >> height >> fx >> fy >> cx >> cy >> qx >> qw >> t0
        >> start.x() >> start.y() >> start.z())) {
    return 2;
  }
  ov_msckf::VioManagerOptions options;
  options.state_options.num_cameras = 1;
  options.use_stereo = false;
  options.use_aruco = false;
  options.use_multi_threading_subs = false;
  options.use_multi_threading_pubs = false;
  options.num_opencv_threads = 1;
  options.vec_dw << 1, 0, 0, 1, 0, 1;
  options.vec_da = options.vec_dw;
  options.vec_tg.setZero();
  options.q_ACCtoIMU << 0, 0, 0, 1;
  options.q_GYROtoIMU = options.q_ACCtoIMU;

  Eigen::Matrix<double, 8, 1> calibration;
  calibration << fx, fy, cx, cy, 0, 0, 0, 0;
  auto camera = std::make_shared<ov_core::CamRadtan>(width, height);
  camera->set_value(calibration);
  options.camera_intrinsics.emplace(0, camera);
  // OpenCV camera right/down/forward relative to a level ENU-aligned IMU.
  Eigen::Matrix<double, 7, 1> extrinsics;
  extrinsics << qx, 0, 0, qw, 0, 0, 0;
  options.camera_extrinsics.emplace(0, extrinsics);
  // OpenVINS configures the initializer separately from the estimator.
  options.init_options.num_cameras = options.state_options.num_cameras;
  options.init_options.use_stereo = options.use_stereo;
  options.init_options.camera_intrinsics = options.camera_intrinsics;
  options.init_options.camera_extrinsics = options.camera_extrinsics;
  // initialize_with_gt bypasses the normal transition to the tracking budget.
  options.init_options.init_max_features = options.num_pts;
  if (const char *depth_limit = std::getenv("ARRIVAL_VIO_FEATURE_DEPTH_M")) {
    char *end = nullptr;
    const double max_depth = std::strtod(depth_limit, &end);
    if (end == depth_limit || *end != '\0' || !std::isfinite(max_depth) || max_depth <= options.featinit_options.min_dist) {
      std::fprintf(stderr, "[arrival] Invalid ARRIVAL_VIO_FEATURE_DEPTH_M: %s\n", depth_limit);
      return 6;
    }
    options.featinit_options.max_dist = max_depth;
  }
  std::fprintf(stderr, "[arrival] OpenVINS tracking budget: %d; max feature depth: %.3f m\n",
               options.num_pts, options.featinit_options.max_dist);
  ArrivalVioManager estimator(options);
  Eigen::Matrix<double, 17, 1> initial;
  initial << t0, 0, 0, 0, 1, start, Eigen::Matrix<double, 9, 1>::Zero();
  estimator.initialize_with_gt(initial);

  double t;
  int count;
  while (std::cin >> t >> count) {
    for (int i = 0; i < count; ++i) {
      ov_core::ImuData imu;
      if (!(std::cin >> imu.timestamp >> imu.wm.x() >> imu.wm.y() >> imu.wm.z()
            >> imu.am.x() >> imu.am.y() >> imu.am.z())) {
        return 3;
      }
      estimator.feed_measurement_imu(imu);
    }
    if (std::cin.get() != '\n') {
      return 4;
    }
    ov_core::CameraData frame;
    frame.timestamp = t;
    frame.sensor_ids = {0};
    frame.images.emplace_back(height, width, CV_8UC1);
    frame.masks.emplace_back(cv::Mat::zeros(height, width, CV_8UC1));
    auto &image = frame.images.front();
    if (!std::cin.read(reinterpret_cast<char *>(image.data), image.total())) {
      return 5;
    }
    estimator.feed_measurement_camera(frame);
    const auto state = estimator.get_state();
    const auto p = state->_imu->pos();
    const auto q = state->_imu->quat();
    const auto updated_features = estimator.get_good_features_MSCKF().size();
    std::fprintf(stderr, "[arrival] t=%.3f active_tracks=%zu msckf_used=%zu slam_landmarks=%zu\n",
                 t, estimator.active_camera_tracks(), updated_features, estimator.get_features_SLAM().size());
    std::fprintf(response.get(), "%.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %zu\n",
                 state->_timestamp, p(0), p(1), p(2), q(0), q(1), q(2), q(3), updated_features);
    std::fflush(response.get());
  }
}

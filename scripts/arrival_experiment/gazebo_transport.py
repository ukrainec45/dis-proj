"""Gazebo Harmonic transport worker for the distro Python, independent of Colab's Python."""

import json
import math
from pathlib import Path
import sys
from threading import Condition
from time import monotonic

from gz.msgs10.boolean_pb2 import Boolean
from gz.msgs10.camera_info_pb2 import CameraInfo
from gz.msgs10.image_pb2 import Image, RGB_INT8, R_FLOAT32
from gz.msgs10.pose_pb2 import Pose
from gz.msgs10.pose_v_pb2 import Pose_V
from gz.msgs10.world_control_pb2 import WorldControl
from gz.transport13 import Node


def stamp(message):
    time = message.header.stamp
    return time.sec * 1_000_000_000 + time.nsec


class Camera:
    def __init__(self):
        self.node = Node()
        self.ready = Condition()
        self.target = None
        self.arrived = None
        self.last_frame = -1
        self.calibration = None
        self.frames = {}
        for message, topic, callback in (
            (Pose_V, "/world/arrival/pose/info", self.pose),
            (CameraInfo, "/arrival/rgbd/camera_info", self.info),
            (Image, "/arrival/rgbd/image", self.rgb),
            (Image, "/arrival/rgbd/depth_image", self.depth),
        ):
            if not self.node.subscribe(message, topic, callback):
                raise RuntimeError(f"Cannot subscribe to {topic}")

    def pose(self, message):
        with self.ready:
            if self.target is None or self.arrived is not None or stamp(message) <= self.last_frame:
                return
            for pose in message.pose:
                if pose.name == "arrival_camera":
                    position = pose.position
                    if math.dist(self.target, (position.x, position.y, position.z)) < 1e-5:
                        self.arrived = stamp(message)
                        self.ready.notify_all()
                    return

    def info(self, message):
        with self.ready:
            self.calibration = list(message.intrinsics.k)
            self.ready.notify_all()

    def rgb(self, message):
        self.add_frame("rgb", message)

    def depth(self, message):
        self.add_frame("depth", message)

    def add_frame(self, kind, message):
        with self.ready:
            key = stamp(message)
            if key <= self.last_frame:
                return
            self.frames.setdefault(key, {})[kind] = message
            if len(self.frames) > 8:
                del self.frames[min(self.frames)]
            self.ready.notify_all()

    def request(self, service, message, server, timeout):
        deadline = monotonic() + timeout
        while monotonic() < deadline:
            if not Path(f"/proc/{server}").exists():
                raise RuntimeError("Gazebo exited while waiting for " + service)
            success, reply = self.node.request("/world/arrival/" + service, message, type(message), Boolean, 1000)
            if success and reply.data:
                return
        raise TimeoutError("No response from Gazebo service " + service)

    def capture(self, coordinates, server, timeout):
        with self.ready:
            self.frames.clear()
            self.target, self.arrived = coordinates, None
        pose = Pose(name="arrival_camera")
        pose.position.x, pose.position.y, pose.position.z = coordinates
        pose.orientation.w = 1
        self.request("set_pose", pose, server, timeout)
        self.request("control", WorldControl(pause=False), server, timeout)
        deadline = monotonic() + timeout
        with self.ready:
            while monotonic() < deadline:
                if self.arrived is not None and self.calibration:
                    for key, pair in sorted(self.frames.items()):
                        if key > self.arrived and len(pair) == 2:
                            self.last_frame = key
                            break
                    else:
                        self.ready.wait(min(1., max(0., deadline - monotonic())))
                        continue
                    break
                self.ready.wait(min(1., max(0., deadline - monotonic())))
            else:
                state = f"pose confirmed={self.arrived is not None}, RGB/depth packets={len(self.frames)}"
                raise TimeoutError(f"Gazebo did not supply a fresh synchronized RGB-D frame ({state})")
        self.request("control", WorldControl(pause=True), server, timeout)
        rgb, depth = pair["rgb"], pair["depth"]
        if ((rgb.width, rgb.height) != (depth.width, depth.height)
                or rgb.pixel_format_type != RGB_INT8 or rgb.step != rgb.width * 3
                or depth.pixel_format_type != R_FLOAT32 or depth.step != depth.width * 4):
            raise RuntimeError("Unexpected Gazebo RGB-D encoding")
        return rgb, depth, self.calibration


if __name__ == "__main__":
    camera = Camera()
    server = int(sys.argv[1])
    output = sys.stdout.buffer
    for line in sys.stdin:
        request = json.loads(line)
        rgb, depth, calibration = camera.capture(request["pose"], server, request["timeout"])
        header = [rgb.width, rgb.height, calibration, len(rgb.data), len(depth.data)]
        output.write(json.dumps(header).encode("ascii") + b"\n")
        output.write(rgb.data)
        output.write(depth.data)
        output.flush()


"""Apply the optical effect of a georeferenced smoke layer to RGB-D frames."""

import cv2
import numpy as np
from affine import Affine

from ..scene import SENSOR_CAMERA_TO_ENU


class SmokeRenderer:
    """Integrate extinction along camera rays between the camera and terrain."""

    def __init__(self, renderer, field_path, settings):
        self.renderer = renderer
        self.width, self.height, self.K = renderer.width, renderer.height, renderer.K
        self.camera_to_enu = getattr(renderer, "camera_to_enu", SENSOR_CAMERA_TO_ENU)
        with np.load(field_path, allow_pickle=False) as field:
            self.ceiling = field["ceiling_m"]
            self.inverse = ~Affine(*field["transform"])
        self.extinction = settings["extinction_m_inv"]
        self.airlight = (np.asarray(settings["airlight_rgb"], dtype=np.float32) / 255.) ** 2.2
        self.step = settings["ray_step_m"]
        self.stride = max(1, int(np.ceil(self.width / 320)))
        self.sample = slice(self.stride // 2, None, self.stride)
        px, py = np.meshgrid(np.arange(self.width)[self.sample], np.arange(self.height)[self.sample])
        rays = np.stack((px, py, np.ones_like(px)), axis=-1) @ np.linalg.inv(self.K).T
        rays = (rays @ self.camera_to_enu.T).astype(np.float32)
        self.ray_scale = np.linalg.norm(rays, axis=-1)
        self.east, self.north, self.up = np.moveaxis(rays / self.ray_scale[..., None], -1, 0)

    def capture(self, pose):
        rgb, depth = self.renderer.capture(pose)
        return self.apply(rgb, depth, pose), depth

    def apply(self, rgb, depth, pose):
        valid = np.isfinite(depth) & (depth > 0)
        sample_depth = depth[self.sample, self.sample].astype(np.float32, copy=False)
        length = np.where(valid[self.sample, self.sample], sample_depth * self.ray_scale, 0.)
        col, row = self.inverse * (pose[0], pose[1])
        vx = self.inverse.a * self.east + self.inverse.b * self.north
        vy = self.inverse.d * self.east + self.inverse.e * self.north
        end_col, end_row = col + length * vx, row + length * vy
        if (min(col, end_col.min()) >= self.ceiling.shape[1] or max(col, end_col.max()) < 0
                or min(row, end_row.min()) >= self.ceiling.shape[0] or max(row, end_row.max()) < 0):
            return rgb
        through_smoke = np.zeros(length.shape, dtype=np.float32)
        # Equal physical steps account for the longer distances of oblique rays.
        for start in np.arange(0, length.max(), self.step, dtype=np.float32):
            segment = np.clip(length - start, 0, self.step)
            distance = start + .5 * segment
            map_x = (col + distance * vx - .5).astype(np.float32, copy=False)
            map_y = (row + distance * vy - .5).astype(np.float32, copy=False)
            smoke_top = cv2.remap(self.ceiling, map_x, map_y, cv2.INTER_NEAREST,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=-1e6)
            through_smoke += segment * ((pose[2] + distance * self.up) <= smoke_top)
        opacity = -np.expm1(-self.extinction * through_smoke)
        if self.stride > 1:
            opacity = cv2.resize(opacity, (self.width, self.height), interpolation=cv2.INTER_LINEAR)
        affected = valid & (opacity > 0)
        if not affected.any():
            return rgb
        output = rgb.copy()
        alpha = opacity[affected, None]
        radiance = (rgb[affected].astype(np.float32) / 255.) ** 2.2
        blended = radiance * (1. - alpha) + self.airlight * alpha
        output[affected] = np.rint(255. * blended ** (1. / 2.2)).astype(np.uint8)
        return output

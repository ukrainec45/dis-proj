"""Render calibrated synthetic camera frames from aligned orthophoto and DEM rasters."""

from dataclasses import dataclass
from math import ceil

from affine import Affine
import cv2
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from scipy.spatial.transform import Rotation

from scripts.visibility_localization.data import Reference

from .scene import NADIR


@dataclass(frozen=True)
class RasterGrid:
    transform: Affine
    width: int
    height: int

    @classmethod
    def from_bounds(cls, bounds, pixel_size):
        west, south, east, north = bounds
        width, height = ceil((east - west) / pixel_size), ceil((north - south) / pixel_size)
        if not (0 < width < 32767 and 0 < height < 32767) or width * height > 80_000_000:
            raise ValueError("Raster window is too large. Increase --map-resolution or use a smaller route area.")
        return cls(Affine(pixel_size, 0, west, 0, -pixel_size, north), width, height)

    @property
    def resolution(self):
        return np.array([self.transform.a, -self.transform.e])

    def pixels(self, east, north):
        return ((east - self.transform.c) / self.transform.a - .5).astype(np.float32), (
            (north - self.transform.f) / self.transform.e - .5).astype(np.float32)

    @property
    def reference_origin(self):
        x, y = self.transform * (.5, .5)
        return np.array([x, -y])

    def read(self, path, crs, *, elevation=False):
        with rasterio.open(path) as data:
            options = dict(crs=crs, transform=self.transform, width=self.width, height=self.height,
                           resampling=Resampling.bilinear)
            if elevation:
                with WarpedVRT(data, **options, dtype="float32", nodata=np.nan) as vrt:
                    return vrt.read(1)
            if data.count < 3 or any(dtype != "uint8" for dtype in data.dtypes[:3]):
                raise ValueError(f"Expected a georeferenced 8-bit RGB orthophoto: {path}")
            if data.count == 3:
                options["add_alpha"] = True
            with WarpedVRT(data, **options) as vrt:
                rgb = np.ascontiguousarray(np.moveaxis(vrt.read((1, 2, 3)), 0, -1))
                return rgb, vrt.dataset_mask()


def remap(data, col, row, *, fill=0.):
    return cv2.remap(data, col, row, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=fill)


class OrthophotoRenderer:
    """Project a pinhole RGB-D camera onto the DEM in a local metric frame."""

    def __init__(self, rgb, coverage, rgb_grid, dem, dem_grid, *, width, height, hfov, tilt):
        if not (0 < hfov < 180 and 0 <= abs(tilt) < 45 and width >= 32 and height >= 32):
            raise ValueError("Use a positive camera resolution, 0 < HFOV < 180, and absolute tilt < 45 degrees.")
        self.rgb, self.coverage, self.rgb_grid = rgb, coverage, rgb_grid
        self.dem, self.dem_grid = dem, dem_grid
        self.width, self.height = width, height
        self.camera_to_enu = Rotation.from_euler("x", tilt, degrees=True).as_matrix() @ NADIR
        focal = width / (2 * np.tan(np.deg2rad(hfov / 2)))
        cx, cy = (width - 1) / 2, (height - 1) / 2
        self.K = np.array([[focal, 0., cx], [0., focal, cy], [0., 0., 1.]])
        u, v = np.meshgrid((np.arange(width, dtype=np.float32) - cx) / focal,
                           (np.arange(height, dtype=np.float32) - cy) / focal)
        rays = np.stack((u, v, np.ones_like(u)), axis=-1) @ self.camera_to_enu.T
        self.east, self.north, self.up = (np.ascontiguousarray(a, dtype=np.float32)
                                          for a in np.moveaxis(rays, -1, 0))
        if np.max(self.up) >= 0:
            raise ValueError("The calibrated camera has rays above the terrain horizon.")

    def ground(self, xy):
        col, row = self.dem_grid.pixels(xy[:, 0], xy[:, 1])
        return remap(self.dem, col[None], row[None], fill=float("nan"))[0]

    def capture(self, pose):
        x, y, z = pose
        surface, = self.ground(np.array([[x, y]]))
        if not np.isfinite(surface) or surface >= z:
            return np.zeros((self.height, self.width, 3), np.uint8), np.full(
                (self.height, self.width), np.nan, np.float32)
        depth = (surface - z) / self.up
        # Refine each ray's intersection with the bilinear DEM. Reject rays
        # that leave coverage or do not converge on the surface.
        for _ in range(8):
            axes = self.dem_grid.pixels(x + depth * self.east, y + depth * self.north)
            elevation = remap(self.dem, *axes, fill=float("nan"))
            refined = (elevation - z) / self.up
            residual = np.abs(depth - refined)
            depth = refined
            if not np.any(residual > .03):
                break
        axes = self.rgb_grid.pixels(x + depth * self.east, y + depth * self.north)
        rgb = remap(self.rgb, *axes)
        valid = np.isfinite(depth) & (depth > .01) & (residual <= .1)
        valid &= remap(self.coverage, *axes) == 255
        rgb[~valid] = 0
        depth[~valid] = np.nan
        return rgb, depth

    def reference(self, name, identity, rgb, plane_z):
        return Reference(name, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), self.dem,
                         self.rgb_grid.resolution, self.rgb_grid.reference_origin,
                         self.dem_grid.resolution, self.dem_grid.reference_origin,
                         plane_z, identity)


"""Transfer the frozen geometry models to a map for research simulation."""
from functools import lru_cache

from affine import Affine
import geopandas as gpd
import numpy as np
from pyproj import Transformer
import rasterio
from rasterio.enums import ColorInterp, Resampling
from rasterio.vrt import WarpedVRT
from rasterio.windows import transform
from shapely import Point, prepare, union_all

from scripts.correction_models.artifacts import load_verified
from scripts.correction_models.contracts import CorrectionQuery
from scripts.correction_models.models import FrozenModel
from scripts.correction_models.prediction import Predictor
from scripts.correction_models.raster import RasterMap, WindowReference, bounded_window, geometry_bounds

from .simulation import Correction


class ResearchRaster(RasterMap):
    def __init__(self, image, dem, crs, mask_pixel_m):
        super().__init__(image, dem, target_crs=crs)
        with self._open_image() as src:
            self.native = np.array([src.transform.a, -src.transform.e])
            w, h = np.ceil(np.array([src.width, src.height]) * self.native / mask_pixel_m).astype(int)
            self.mask_transform = src.transform * Affine.scale(src.width / w, src.height / h)
        with rasterio.open(image) as src, WarpedVRT(
            src, crs=crs, transform=self.mask_transform, width=int(w), height=int(h),
            resampling=Resampling.nearest, add_alpha=ColorInterp.alpha not in src.colorinterp,
        ) as vrt:
            self.mask = vrt.dataset_mask() > 0
        with rasterio.open(dem) as src:
            self.dem = src.read(1, masked=True).astype(float).filled(np.nan)
            self.dem_inverse = ~src.transform
            self.dem_crs = Transformer.from_crs(crs, src.crs, always_xy=True)

    def plane_at(self, xy):
        col, row = np.floor(self.dem_inverse * self.dem_crs.transform(*xy)).astype(int)
        if not (0 <= row < self.dem.shape[0] and 0 <= col < self.dem.shape[1]):
            raise ValueError('No valid DEM height at planned position')
        height = self.dem[row, col]
        if not np.isfinite(height):
            raise ValueError('No valid DEM height at planned position')
        return float(height)

    def geometry_window(self, query):
        z = self.plane_at(query.position[:2])
        window = bounded_window(geometry_bounds(query, z), self.mask_transform,
                                self.mask.shape[1], self.mask.shape[0])
        affine = transform(window, self.mask_transform)
        resolution = np.array([affine.a, -affine.e])
        return WindowReference(None, self.mask[window.toslices()], affine, self.crs,
                               resolution, self.native, z)


class CorrectionMap:
    def __init__(self, image, dem, visibility_zones, crs, *, mask_pixel_m=.5):
        self.reference = ResearchRaster(image, dem, crs, mask_pixel_m)
        frame = gpd.read_file(visibility_zones).to_crs(crs) if visibility_zones is not None else None
        self.smoke = union_all(frame.geometry.to_numpy() if frame is not None else [])
        prepare(self.smoke)
        self.crs = crs

    def outside_smoke(self, xy):
        return not self.smoke.covers(Point(xy))


class ForestCorrection:
    def __init__(self, correction_map, frozen_run, name, altitude, *, camera=None,
                 absolute_altitude=False, sigma_floor=None):
        self.map = correction_map
        root = frozen_run.parent
        manifest = load_verified(frozen_run)
        model = FrozenModel.load(root / "models" / f"{name}.json")
        if model.model_id != manifest["model_ids"][name] or model.artifact["embedding_dim"]:
            raise ValueError("expected a frozen non-embedding forest and its original model ID")
        self.model_id = model.model_id
        self.altitude = altitude
        self.absolute_altitude = absolute_altitude
        self.sigma_floor = sigma_floor
        self.predictor = Predictor(model, self.map.reference, calibrated=True,
                                   experimental_transfer_map_ids=[self.map.reference.map_id])
        features = model.artifact["features"]
        self.sigma_limits = tuple(model.artifact[key][features.index("sigma_major_m")]
                                  for key in ("minimum", "maximum"))
        self.shape = (1080, 1440)
        h, w = self.shape
        focal = w / (2 * np.tan(np.deg2rad(74 / 2)))
        self.intrinsics = np.array([[focal, 0, w / 2], [0, focal, h / 2], [0, 0, 1]])
        self.orientation = None
        if camera is not None:
            self.shape, self.intrinsics, self.orientation = camera

    def __call__(self, nominal, direction, sigma):
        if self.sigma_floor is not None:
            sigma = max(self.sigma_floor, sigma)
        if not self.sigma_limits[0] <= sigma <= self.sigma_limits[1]:
            return "outside_training_sigma"
        return self._lookup(tuple(nominal), tuple(direction), sigma)

    @lru_cache(maxsize=512)
    def _lookup(self, nominal, direction, sigma):
        forward = np.array([*direction, 0.0])
        right = np.array([direction[1], -direction[0], 0.0])
        down = np.array([0.0, 0.0, -1.0])
        c, s = np.cos(np.deg2rad(5)), np.sin(np.deg2rad(5))
        orientation = np.column_stack([right, -c * forward + s * down, s * forward + c * down])
        if self.orientation is not None:
            orientation = self.orientation
        try:
            z = self.altitude if self.absolute_altitude else self.map.reference.plane_at(nominal) + self.altitude
            query = CorrectionQuery(
                position=[*nominal, z], crs=self.map.crs, camera_to_enu=orientation,
                K=self.intrinsics, dist=np.zeros(5), image_shape=self.shape,
                covariance_xy=np.eye(2) * sigma ** 2, yaw_sigma_deg=5, tilt_sigma_deg=2,
                z_sigma_m=5, scenario="clear" if self.map.outside_smoke(nominal) else "smoke_extreme",
                map_id=self.map.reference.map_id,
            )
            result = self.predictor.predict_correction(query)
        except ValueError as error:
            return str(error)
        if result["probabilities"] is None:
            return result["reason"]
        if result["unresolved_outcome_mass"] > 1e-9:
            return "unresolved_outcome_mass"
        outcomes = result["accepted_error_distribution"]
        return Correction(np.asarray(outcomes["xy_m"]).reshape(-1, 2),
                          np.asarray(outcomes["weights"]))

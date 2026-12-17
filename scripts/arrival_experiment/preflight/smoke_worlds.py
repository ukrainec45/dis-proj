"""Regenerate the Gazebo world bundle with smoke layers and comparison images."""

import argparse
from pathlib import Path
from shutil import copyfile, make_archive, rmtree
from uuid import uuid4

from affine import Affine
import cv2
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from rasterio.features import rasterize
from shapely import box
from shapely.affinity import translate

from ..orthophoto_camera import OrthophotoRenderer, RasterGrid
from ..planning import read_json, save_json
from ..scene import SENSOR_TILT_DEG
from .smoke import SmokeRenderer


SMOKE = dict(model="localized_optical_extinction", extinction_m_inv=.15, height_agl_m=60.,
             airlight_rgb=[118, 116, 114], ray_step_m=2., field_pixel_m=2.)


def texture_tiles(world, assets):
    tiles = {}
    for name in assets:
        path = world / name
        if path.suffix == ".png":
            _, x, y = path.stem.split("_")
            tiles[int(x), int(y)] = path
    if not tiles:
        raise ValueError(f"No terrain textures in {world}")
    return tiles


def read_tile(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise OSError(f"Could not read {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def bounds_of_tiles(tiles, side):
    east, north = zip(*tiles)
    return min(east), min(north), max(east) + side, max(north) + side


def grid_texture(tiles, side, bounds, pixel):
    # Terrain tiles and this output grid are aligned on whole metre bounds.
    grid = RasterGrid.from_bounds(bounds, pixel)
    west, _, _, north = bounds
    image = np.zeros((grid.height, grid.width, 3), dtype=np.uint8)
    for (x, y), path in tiles.items():
        top, left = round((north - y - side) / pixel), round((x - west) / pixel)
        size = round(side / pixel)
        a, b = max(0, left), min(grid.width, left + size)
        c, d = max(0, top), min(grid.height, top + size)
        if a >= b or c >= d:
            continue
        tile = read_tile(path)
        if tile.shape[:2] != (size, size):
            tile = cv2.resize(tile, (size, size), interpolation=cv2.INTER_AREA)
        image[c:d, a:b] = tile[c-top:d-top, a-left:b-left]
    return grid, image


def local_dem(grid, path, metadata):
    x, y, z = metadata["origin_xyz_m"]
    placed = RasterGrid(Affine.translation(x, y) * grid.transform, grid.width, grid.height)
    return placed.read(path, metadata["crs"], elevation=True) - z


def smoke_polygons(inputs, metadata, extent):
    path = inputs / "visibility_zones.geojson"
    if not path.is_file():
        return []
    x, y = metadata["origin_xyz_m"][:2]
    zones = gpd.read_file(path).to_crs(metadata["crs"])
    area = box(*extent)
    polygons = [translate(zone, xoff=-x, yoff=-y).intersection(area)
                for zone in zones.geometry if not zone.is_empty]
    return [polygon for polygon in polygons if polygon.area > 0]


def rasterize_polygons(polygons, grid):
    return rasterize(polygons, out_shape=(grid.height, grid.width), transform=grid.transform,
                     fill=0, default_value=1, dtype=np.uint8).astype(bool)


def write_smoke_field(path, polygons, inputs, metadata):
    bounds = np.asarray([p.bounds for p in polygons])
    bounds = (*bounds[:, :2].min(axis=0), *bounds[:, 2:].max(axis=0))
    grid = RasterGrid.from_bounds(bounds, SMOKE["field_pixel_m"])
    dem = local_dem(grid, inputs / "dem.tif", metadata)
    valid = rasterize_polygons(polygons, grid) & np.isfinite(dem)
    if not valid.any():
        raise ValueError(f"No intersections of smoke polygons and DEM at {inputs.name}")
    ceiling = np.where(valid, dem + SMOKE["height_agl_m"], -1e6).astype(np.float32)
    np.savez_compressed(path, ceiling_m=ceiling, transform=tuple(grid.transform)[:6])


def overview(path, site, tiles, side, extent, polygons, metadata):
    grid, rgb = grid_texture(tiles, side, extent, 5.)
    smoky = rgb.copy()
    if polygons:
        pixels = rasterize_polygons(polygons, grid) & np.any(rgb != 0, axis=-1)
        transmission = np.exp(-SMOKE["extinction_m_inv"] * SMOKE["height_agl_m"])
        values = (rgb[pixels].astype(np.float32) / 255.) ** 2.2
        airlight = (np.asarray(SMOKE["airlight_rgb"]) / 255.) ** 2.2
        smoky[pixels] = np.rint(255 * (values * transmission + airlight * (1 - transmission)) ** (1 / 2.2))
    west, south, east, north = extent
    fig, axes = plt.subplots(1, 2, figsize=(11, 6), layout="constrained")
    for ax, image, label in zip(axes, (rgb, smoky), ("Чистий ортофотоплан", "Густий дим" if polygons else "Контрольна ділянка")):
        ax.imshow(image, extent=(west, east, south, north))
        for key, color, name in (("time_only_astar", "#34d4ff", "A* за часом"),
                                 ("emoa_post", "#ffbb38", "EMOA*")):
            route = metadata["routes"].get(key)
            if route:
                ax.plot(*np.asarray(route["xy"]).T, color=color, lw=1.2, label=name)
        ax.set(title=label, xlabel="Схід, м", ylabel="Північ, м")
    if axes[1].lines:
        axes[1].legend(loc="best")
    fig.suptitle(site)
    fig.savefig(path, dpi=155)
    plt.close(fig)


def camera_preview(path, site, tiles, side, polygons, inputs, metadata, field):
    # Pick an interior point in the largest zone that actually overlaps a terrain tile.
    tile_boxes = [box(x, y, x + side, y + side) for x, y in tiles]
    pieces = [polygon.intersection(tile) for polygon in polygons for tile in tile_boxes
              if polygon.intersects(tile)]
    point = max(pieces, key=lambda piece: piece.area).representative_point()
    x, y = round(point.x), round(point.y)
    bounds = (x - 125, y - 125, x + 125, y + 125)
    grid, rgb = grid_texture(tiles, side, bounds, .5)
    dem_grid = RasterGrid.from_bounds(bounds, 2.)
    dem = local_dem(dem_grid, inputs / "dem.tif", metadata)
    camera = OrthophotoRenderer(rgb, (255 * np.any(rgb != 0, axis=-1)).astype(np.uint8), grid,
                                 dem, dem_grid, width=640, height=480, hfov=74, tilt=SENSOR_TILT_DEG)
    terrain, = camera.ground(np.array([[x, y]], dtype=float))
    pose = (x, y, float(terrain + 75))
    clean, depth = camera.capture(pose)
    smoky = SmokeRenderer(camera, field, SMOKE).apply(clean, depth, pose)
    if np.array_equal(clean, smoky):
        raise ValueError(f"Preview camera did not see smoke at {site}")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, image, label in zip(axes, (clean, smoky), ("Чистий кадр", "Кадр із густим димом")):
        ax.imshow(image)
        ax.set_title(label)
        ax.axis("off")
    fig.suptitle(f"{site} · проєкція ортофото та DEM · 75 м над поверхнею")
    fig.savefig(path, dpi=145)
    plt.close(fig)


def regenerate(bundle, output):
    output = output.resolve()
    archive = output.with_suffix(".zip")
    if output.exists() or archive.exists():
        raise FileExistsError(f"Select a new output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    # A regular sibling directory inherits the workspace ACL on Windows.
    temporary = output.parent / f".building-smoke-{uuid4().hex}"
    temporary.mkdir()
    try:
        staging = temporary / "smoke_worlds"
        previews = staging / "previews"
        previews.mkdir(parents=True)
        worlds = sorted((bundle / "results").glob("*/gazebo/world.json"))
        if not worlds:
            raise FileNotFoundError(f"No Gazebo worlds in {bundle / 'results'}")
        for manifest in worlds:
            source = manifest.parent
            site = source.parent.name
            inputs = bundle / "inputs" / site
            metadata = read_json(manifest)
            tiles = texture_tiles(source, metadata["assets"])
            side = metadata["tile_size_m"]
            extent = bounds_of_tiles(tiles, side)
            polygons = smoke_polygons(inputs, metadata, extent)
            world = staging / site
            world.mkdir()
            for name in (metadata["world"], *metadata["assets"]):
                copyfile(source / name, world / name)
            metadata["smoke_condition"] = "dense_smoke" if polygons else "clear_control"
            if polygons:
                field = world / "smoke.npz"
                write_smoke_field(field, polygons, inputs, metadata)
                metadata["smoke"] = dict(SMOKE, asset=field.name)
                metadata["assets"].append(field.name)
                camera_preview(previews / f"{site}_camera.png", site, tiles, side, polygons,
                               inputs, metadata, field)
            overview(previews / f"{site}_map.png", site, tiles, side, extent, polygons, metadata)
            save_json(world / "world.json", metadata)
            print(f"{site}: {metadata['smoke_condition']}", flush=True)
        packed = Path(make_archive(str(temporary / "bundle"), "zip",
                                   root_dir=temporary, base_dir="smoke_worlds"))
        packed.replace(archive)
        staging.replace(output)
    finally:
        if temporary.resolve() == temporary:
            rmtree(temporary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    regenerate(args.bundle.resolve(), (args.output or args.bundle / "smoke_worlds").resolve())


if __name__ == "__main__":
    main()

"""Build textured terrain tiles and replay coordinates from georeferenced inputs."""

from pathlib import Path
from xml.etree import ElementTree as ET

import cv2
import numpy as np
from affine import Affine
from shapely import LineString, box, union_all

from ..gazebo_world import write_world
from ..orthophoto_camera import RasterGrid
from ..planning import save_json


TILE = 960
STEP = 30
PIXEL = .5
BUFFER = 200


def make_sdf():
    root = ET.fromstring("""<sdf version="1.9"><world name="arrival">
      <physics name="arrival" type="ignored"><max_step_size>0.01</max_step_size></physics>
      <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
      <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
      <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
      <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors">
        <render_engine>ogre2</render_engine>
      </plugin>
      <scene><ambient>0.75 0.75 0.75 1</ambient><background>0 0 0 1</background></scene>
      <light name="sun" type="directional">
        <diffuse>0.4 0.4 0.4 1</diffuse><direction>-0.34 0.27 -0.9</direction>
      </light>
      <model name="terrain"><static>true</static><link name="ground"/></model>
    </world></sdf>""")
    return root, root.find("./world/model/link")


def tile_faces(valid):
    size = valid.shape[1]
    for row, col in np.argwhere(valid):
        nw = row * (size + 1) + col + 1
        ne, sw = nw + 1, nw + size + 1
        se = sw + 1
        yield nw, sw, ne
        yield ne, sw, se


def mesh_text(dem, x, y, valid):
    size = valid.shape[0]
    vertices = [
        f"v {x + col * STEP:.3f} {y + TILE - row * STEP:.3f} {height:.4f}"
        for (row, col), height in np.ndenumerate(np.nan_to_num(dem, nan=0.))
    ]
    uv = [f"vt {col / size:.8f} {1 - row / size:.8f}"
          for row in range(size + 1) for col in range(size + 1)]
    south, east = np.gradient(dem, STEP)
    lengths = np.sqrt(east**2 + south**2 + 1)
    vectors = np.stack((-east / lengths, south / lengths, 1 / lengths), axis=-1)
    vectors[~np.isfinite(vectors).all(axis=-1)] = (0, 0, 1)
    normals = [f"vn {a:.6f} {b:.6f} {c:.6f}" for a, b, c in vectors.reshape(-1, 3)]
    faces = ["f " + " ".join(f"{i}/{i}/{i}" for i in face) for face in tile_faces(valid)]
    return "\n".join([*vertices, *uv, *normals, *faces]) + "\n"


def add_tile(link, directory, x, y, rgb, dem, valid):
    name = f"tile_{x}_{y}"
    obj, png = f"{name}.obj", f"{name}.png"
    (directory / obj).write_text(mesh_text(dem, x, y, valid), encoding="ascii")
    if not cv2.imwrite(str(directory / png), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
        raise OSError(f"Could not save {png}")
    visual = ET.SubElement(link, "visual", name=name)
    ET.SubElement(ET.SubElement(ET.SubElement(visual, "geometry"), "mesh"), "uri").text = obj
    material = ET.SubElement(visual, "material")
    ET.SubElement(material, "diffuse").text = "1 1 1 1"
    pbr = ET.SubElement(ET.SubElement(material, "pbr"), "metal")
    ET.SubElement(pbr, "albedo_map").text = png
    ET.SubElement(pbr, "roughness").text = "1"
    ET.SubElement(pbr, "metalness").text = "0"
    collision = ET.SubElement(link, "collision", name=name)
    ET.SubElement(ET.SubElement(ET.SubElement(collision, "geometry"), "mesh"), "uri").text = obj
    return obj, png


def export_world(files, routes, directory, *, crs, clearance):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    origin = np.asarray(next(iter(routes.values()))["xy_m"][0])
    local = {method: np.asarray(route["xy_m"]) - origin for method, route in routes.items()}
    paths = {method: LineString(xy) for method, xy in local.items()}
    footprint = union_all([path.buffer(BUFFER) for path in paths.values()])
    west, south, east, north = footprint.bounds
    size = TILE // STEP
    elevation_origin = RasterGrid(
        Affine.translation(*origin) * Affine.translation(-STEP / 2, STEP / 2)
        * Affine.scale(STEP, -STEP), 1, 1).read(files["dem"], crs, elevation=True)[0, 0]
    if not np.isfinite(elevation_origin):
        raise ValueError("The shared start has no terrain height")
    root, link = make_sdf()
    assets, gaps, terrain = [], [], {}
    for x in range(int(np.floor(west / TILE)) * TILE, int(np.ceil(east / TILE)) * TILE, TILE):
        for y in range(int(np.floor(south / TILE)) * TILE, int(np.ceil(north / TILE)) * TILE, TILE):
            tile = box(x, y, x + TILE, y + TILE)
            if not footprint.intersects(tile):
                continue
            transform = Affine.translation(origin[0] + x, origin[1] + y + TILE)
            dem = RasterGrid(transform * Affine.translation(-STEP / 2, STEP / 2)
                             * Affine.scale(STEP, -STEP), size + 1, size + 1).read(
                                 files["dem"], crs, elevation=True) - elevation_origin
            rgb, coverage = RasterGrid(transform * Affine.scale(PIXEL, -PIXEL),
                                       int(TILE / PIXEL), int(TILE / PIXEL)).read(files["rgb_image"], crs)
            pixels = int(STEP / PIXEL)
            rgb_valid = coverage.reshape(size, pixels, size, pixels).any(axis=(1, 3))
            rgb[coverage == 0] = 0
            finite = np.isfinite(dem)
            valid = rgb_valid & finite[:-1, :-1] & finite[:-1, 1:] & finite[1:, :-1] & finite[1:, 1:]
            if valid.any():
                assets.extend(add_tile(link, directory, x, y, rgb, dem, valid))
            terrain[x, y] = dem, valid
            if not valid.all():
                gaps.append(dict(east_m=x, north_m=y, missing_cells=int((~valid).sum())))
    if not assets:
        raise ValueError("No terrain tiles with overlapping RGB and DEM coverage")
    ready = {}
    for method, path in paths.items():
        xy = local[method]
        step_count = int(np.ceil(path.length / 2)) + 1
        points = np.array([path.interpolate(t, normalized=True).coords[0]
                           for t in np.linspace(0, 1, step_count)])
        heights = np.array([terrain_height(terrain, east, north) for east, north in points])
        complete = bool(np.isfinite(heights).all())
        ready[method] = dict(xy=xy.tolist(), durations_s=routes[method]["durations_s"],
                             period_s=routes[method]["period_s"],
                             sigma_by_event_m=routes[method]["sigma_by_event_m"],
                             coverage_complete=complete,
                             altitude_m=float(np.max(heights) + clearance) if complete else None)
    highest = max((route["altitude_m"] for route in ready.values() if route["coverage_complete"]),
                  default=clearance)
    lowest = min(float(np.nanmin(dem)) for dem, valid in terrain.values() if valid.any())
    world_path = directory / "world.sdf"
    write_world(root, world_path)
    save_json(directory / "world.json", dict(
        crs=crs, origin_xyz_m=[*origin.tolist(), float(elevation_origin)],
        world=world_path.name, assets=assets, tile_size_m=TILE, dem_step_m=STEP, rgb_pixel_m=PIXEL,
        depth_far_m=max(100., 2 * (highest - lowest)), coverage_gaps=gaps, routes=ready))


def terrain_height(terrain, east, north):
    x = int(np.floor(east / TILE)) * TILE
    y = int(np.floor(north / TILE)) * TILE
    if (x, y) not in terrain:
        return np.nan
    dem, valid = terrain[x, y]
    col, row = (east - x) / STEP, (y + TILE - north) / STEP
    i, j = min(int(row), valid.shape[0] - 1), min(int(col), valid.shape[1] - 1)
    if not valid[i, j]:
        return np.nan
    u, v = col - j, row - i
    nw, ne = dem[i, j:j+2]
    sw, se = dem[i+1, j:j+2]
    if u + v <= 1:
        return (1-u-v)*nw + u*ne + v*sw
    return (1-v)*ne + (1-u)*sw + (u+v-1)*se

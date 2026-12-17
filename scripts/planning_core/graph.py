"""Common directed graph, physical edge times and continuous terminal edges."""
from collections import defaultdict
from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import count

import numpy as np
from affine import Affine

from scripts.pipeline.chance_constrained.artifacts import load_scene_edges
from scripts.pipeline.utils.flight import edge_travel_time_s
from scripts.pipeline.nav_quality import compute_rgb_localization_metric
from scripts.pipeline.utils.grid import (NEIGHBOR_OFFSETS, cell_center_xy, create_grid,
                                         point_to_cell, segment_circle_entry_fraction)
from scripts.pipeline.utils.raster import read_dem_grid, read_rgb_aoi
from scripts.pipeline.utils.terrain import finite_bilinear_profile

from .layers import sample_layer


GOAL = (-1, -1)


@dataclass(frozen=True, slots=True)
class Edge:
    id: int
    source: tuple[int, int]
    target: tuple[int, int]
    start_xy: tuple[float, float]
    end_xy: tuple[float, float]
    cost: tuple[float, float, float]

    @property
    def duration(self):
        return self.cost[0]


class Graph:
    def __init__(self, start, start_xy, goal_xy, radius, edges, *, finish_at_center=False):
        self.start_xy = tuple(start_xy)
        self.goal_xy = tuple(goal_xy)
        self.radius = float(radius)
        self.finish_at_center = finish_at_center
        initial_radius = 1e-8 if finish_at_center else radius
        self.start = GOAL if np.linalg.norm(np.subtract(start_xy, goal_xy)) <= initial_radius else start
        self.edges = {edge.id: edge for edge in edges}
        self.outgoing = defaultdict(list)
        reverse = defaultdict(list)
        for edge in self.edges.values():
            self.outgoing[edge.source].append(edge)
            reverse[edge.target].append(edge)
        self.lower_bounds = tuple(self._distances(reverse, objective) for objective in range(3))
        self.remaining_time = self.lower_bounds[0]

    @staticmethod
    def _distances(reverse, objective):
        distances = {GOAL: 0.0}
        order = count()
        queue = [(0.0, next(order), GOAL)]
        while queue:
            time, _, target = heappop(queue)
            if time != distances[target]:
                continue
            for edge in reverse[target]:
                estimate = time + edge.cost[objective]
                if estimate < distances.get(edge.source, np.inf):
                    distances[edge.source] = estimate
                    heappush(queue, (estimate, next(order), edge.source))
        return distances

    def points(self, route):
        return np.asarray([self.start_xy, *(edge.end_xy for edge in route)])


def aligned_quality(scene, image):
    """Compute RGB localization quality on the archived planner grid."""
    import geopandas as gpd
    from shapely.geometry import box

    xmin, xmax, ymin, ymax = scene["extent"]
    crs = str(scene["crs"].item())
    aoi = gpd.GeoDataFrame(geometry=[box(xmin, ymin, xmax, ymax)], crs=crs)
    pixels = float(scene["pixel_size_m"])
    cells = float(scene["cell_size_m"])
    rows, cols = scene["grid_shape"]
    side = int(round(cells / pixels))
    rgb, _, _ = read_rgb_aoi(image, aoi, pixels)
    rgb = rgb[:rows * side, :cols * side]
    quality, _, _ = compute_rgb_localization_metric(create_grid(rgb, cells, pixels))
    if quality.shape != (rows, cols):
        raise ValueError("quality layer does not align with the scene graph")
    return np.clip(np.nan_to_num(quality, nan=0.0), 0.0, 1.0)


def _covered_segment(start, end, coverage):
    mask, transform = coverage
    inverse = ~transform
    first, last = np.array(inverse * tuple(start)), np.array(inverse * tuple(end))
    distances = np.linspace(first, last, int(np.ceil(2 * np.linalg.norm(last - first))) + 1)
    cols, rows = np.floor(distances).astype(np.intp).T
    return (rows.min() >= 0 and cols.min() >= 0 and rows.max() < mask.shape[0]
            and cols.max() < mask.shape[1] and mask[rows, cols].all())


def _center_edges(scene, quality, visibility, endpoint, inside, scenario, altitude,
                  airspeed, dem_path, *, from_start=False, first_id=None, area=None,
                  coverage=None):
    from shapely.geometry import LineString, box

    rows, cols = scene["grid_shape"]
    extent = scene["extent"]
    goal = point_to_cell(*endpoint, extent, rows, cols)
    cells = [goal, *((goal[0] + dx, goal[1] + dy) for dx, dy in NEIGHBOR_OFFSETS)]
    cells = [c for c in cells if 0 <= c[0] < cols and 0 <= c[1] < rows and inside(c)]
    centres = {c: cell_center_xy(c[1], c[0], extent, rows, cols) for c in cells}
    occupied = scene["occupancy"]
    half = float(scene["cell_size_m"]) / 2
    blocked = [box(*(xy - half), *(xy + half)) for (col, row), xy in centres.items()
               if occupied[row, col]]
    transform = Affine(*scene["transform"][:6])
    shape = tuple(scene["aligned_raster_shape"][:2])
    dem = read_dem_grid(dem_path, str(scene["crs"].item()), transform, *shape)
    inverse = ~transform
    wind = scene["wind_field"][scenario]
    fractions = np.linspace(0, 1, scene["edge_dem_profile_m"].shape[1])
    for offset, (source, origin) in enumerate(centres.items()):
        line = LineString([origin, endpoint])
        if (occupied[source[1], source[0]] or any(line.intersects(p) for p in blocked)
                or (area is not None and not area.covers(line))
                or (coverage is not None and not _covered_segment(origin, endpoint, coverage))):
            continue
        displacement = endpoint - origin
        samples = origin + fractions[:, None] * displacement
        x, y = inverse * (samples[:, 0], samples[:, 1])
        terrain = finite_bilinear_profile(dem, y - .5, x - .5)
        z0, z1 = scene["dem_center_m"][source[1], source[0]], terrain[-1]
        clearance = np.linspace(z0, z1, len(terrain)) + altitude - terrain
        if not np.all(clearance + 1e-9 >= float(scene["minimum_terrain_clearance_m"])):
            continue
        field = .5 * (wind[source[1], source[0]] + wind[goal[1], goal[0]])
        if not np.linalg.norm(field) < float(scene["max_wind_mps"]):
            continue
        sign = -1 if from_start else 1
        time = edge_travel_time_s(*(sign * displacement), sign * (z1 - z0), field, airspeed)
        if time is not None and time > 0:
            deficit = tuple(time * (1 - sample_layer(layer, source, goal))
                            for layer in (quality, visibility))
            edge_id = (int(scene["edge_count"]) if first_id is None else first_id) + offset
            if from_start:
                yield Edge(edge_id, EXACT_START, source, tuple(endpoint), tuple(origin), (time, *deficit))
            else:
                yield Edge(edge_id, source, GOAL, tuple(origin), tuple(endpoint), (time, *deficit))


EXACT_START = (-2, -2)


def load_graph(scene_path, quality, *, wind, altitude, airspeed, crop=None,
               start=None, goal_cell=None, arrival_radius=None, dem_path=None,
               exact_start=False, area=None, coverage=None):
    scene = load_scene_edges(scene_path)
    rows, cols = scene["grid_shape"]
    extent = scene["extent"]
    radius = float(scene["delivery_radius_m"] if arrival_radius is None else arrival_radius)
    finish_at_center = arrival_radius is not None
    if radius <= 0 or not np.isfinite(radius) or (finish_at_center and dem_path is None):
        raise ValueError("a positive arrival radius and DEM for exact-centre routing are required")
    if exact_start and (start is not None or not finish_at_center):
        raise ValueError("Exact start requires scene mission points and exact-centre routing")
    start = tuple(scene["start_cell_xy"]) if start is None else tuple(start)
    start_xy = tuple(cell_center_xy(start[1], start[0], extent, rows, cols))
    goal_xy = (scene["delivery_center_xy"] if goal_cell is None else
               cell_center_xy(goal_cell[1], goal_cell[0], extent, rows, cols))
    scenario = scene["scenario_ids"].tolist().index(wind)
    height = scene["altitudes_agl_m"].tolist().index(altitude)
    speed = scene["airspeeds_mps"].tolist().index(airspeed)
    values = (scenario, height, speed)
    travel = scene["edge_travel_time_s"][(slice(None), *values)]
    allowed = scene["edge_feasible"][(slice(None), *values)]
    visibility = scene["visibility"][scenario]
    centre_node = point_to_cell(*goal_xy, extent, rows, cols)
    centre_on_grid = np.linalg.norm(cell_center_xy(centre_node[1], centre_node[0], extent,
                                                   rows, cols) - goal_xy) <= 1e-8

    def inside(cell):
        return (crop is None or
                crop[0] <= cell[0] <= crop[1] and crop[2] <= cell[1] <= crop[3])

    if not inside(start) or scene["occupancy"][start[1], start[0]]:
        raise ValueError("start is outside the graph or occupied")
    if area is not None:
        from shapely.geometry import LineString
        from shapely import prepare
        prepare(area)
    edges = []
    for index in np.flatnonzero(allowed):
        u = tuple(scene["edge_start_cell_xy"][index])
        v = tuple(scene["edge_end_cell_xy"][index])
        if not inside(u) or not inside(v):
            continue
        p = scene["edge_start_map_xy"][index]
        q = scene["edge_end_map_xy"][index]
        if area is not None and not area.covers(LineString([p, q])):
            continue
        if coverage is not None and not _covered_segment(p, q, coverage):
            continue
        if finish_at_center:
            if centre_on_grid and u == centre_node:
                continue
            hit = 1.0 if centre_on_grid and v == centre_node else None
        elif goal_cell is None:
            hit = scene["edge_goal_entry_fraction"][index]
        else:
            hit = segment_circle_entry_fraction(p, q, goal_xy, radius)
        terminal = hit is not None and np.isfinite(hit)
        if terminal and hit <= 0:
            continue  # origins already in the circle cannot be reached before termination
        fraction = float(hit) if terminal else 1.0
        time = float(travel[index] * fraction)
        relative_end = tuple(a + (b - a) * fraction for a, b in zip(u, v))
        deficit = tuple(time * (1.0 - sample_layer(layer, u, relative_end))
                        for layer in (quality, visibility))
        edges.append(Edge(int(index), u, GOAL if terminal else v, tuple(p),
                          tuple(p + (q - p) * fraction), (time, *deficit)))
    if finish_at_center and not centre_on_grid:
        edges.extend(_center_edges(scene, quality, visibility, goal_xy, inside, scenario,
                                   altitude, airspeed, dem_path, area=area, coverage=coverage))
    if exact_start and np.linalg.norm(scene["start_map_xy"] - start_xy) > 1e-8:
        start_xy = scene["start_map_xy"]
        edges.extend(_center_edges(scene, quality, visibility, start_xy, inside, scenario,
                                   altitude, airspeed, dem_path, from_start=True,
                                   first_id=int(scene["edge_count"]) + 9, area=area,
                                   coverage=coverage))
        if centre_on_grid:
            edges = [Edge(e.id, e.source, GOAL, e.start_xy, e.end_xy, e.cost)
                     if e.source == EXACT_START and e.target == centre_node else e for e in edges]
        start = EXACT_START
    return Graph(start, start_xy, goal_xy, radius, edges, finish_at_center=finish_at_center)

import csv
from shutil import copytree
from xml.etree import ElementTree as ET

import numpy as np
from affine import Affine
import rasterio
import pytest
from scripts.planning_core.graph import _covered_segment

from ..gazebo import WORKER, write_camera_world
from ..planning import save_json
from . import world as preflight_world
from . import colab_setup
from .replay import read_case
from .smoke import SmokeRenderer
from .__main__ import METHODS, check_site_update, export_code, write_campaign_report


def test_smoke_attenuates_rgb_along_camera_rays_and_preserves_depth(tmp_path):
    class Camera:
        width, height = 32, 32
        K = np.array([[32., 0., 15.5], [0., 32., 15.5], [0., 0., 1.]])
        camera_to_enu = np.diag([1., -1., -1.])

        def capture(self, pose):
            return np.full((32, 32, 3), 240, np.uint8), np.full((32, 32), 20., np.float32)

    field = tmp_path / "smoke.npz"
    transform = Affine.translation(-32., 32.) * Affine.scale(1., -1.)
    np.savez_compressed(field, ceiling_m=np.full((64, 64), 50., np.float32),
                        transform=tuple(transform)[:6])
    camera = Camera()
    renderer = SmokeRenderer(camera, field, dict(extinction_m_inv=.15, ray_step_m=2.,
                                                  airlight_rgb=[118, 118, 118]))
    outside, depth = renderer.capture((100., 0., 20.))
    inside, same_depth = renderer.capture(np.array([0., 0., 20.], dtype=np.float64))
    assert np.all(outside == 240)
    assert inside[16, 16, 0] < 130
    assert np.array_equal(depth, same_depth)


def test_preflight_world_and_rejected_route_relocate(tmp_path, monkeypatch):
    monkeypatch.setattr(preflight_world, "TILE", 120)
    monkeypatch.setattr(preflight_world, "BUFFER", 45)
    bundle = tmp_path / "first"
    site = "Fixture"
    for group in ("code", "inputs", "results"):
        directory = bundle / group
        directory.mkdir(parents=True)
        save_json(directory / "manifest.json", {"sites": {site: {"gazebo": True}}})
    rasters = bundle / "inputs"
    rgb, dem = rasters / "rgb_image.tif", rasters / "dem.tif"
    transform = Affine.translation(499800, 5600250) * Affine.scale(.5, -.5)
    inputs = dict(driver="GTiff", width=1000, height=1000, transform=transform, crs="EPSG:32635")
    with rasterio.open(rgb, "w", count=3, dtype="uint8", **inputs) as target:
        target.write(np.full((3, 1000, 1000), 90, dtype=np.uint8))
    with rasterio.open(dem, "w", count=1, dtype="float32", **inputs) as target:
        target.write(np.full((1, 1000, 1000), 170, dtype=np.float32))
    route = dict(xy_m=[[500000., 5600000.], [500010., 5600010.], [500150., 5600005.]],
                 durations_s=[2., 15.], period_s=10, sigma_by_event_m={"1": 6.})
    results = bundle / "results" / site
    world_dir = results / "gazebo"
    preflight_world.export_world({"rgb_image": rgb, "dem": dem}, {"astar_post": route},
                                 world_dir, crs="EPSG:32635", clearance=60)
    save_json(results / "astar_post.json", dict(origin="best_candidate", route=route))
    copied = tmp_path / "relocated"
    copytree(bundle, copied)
    case, replay, manifest, world = read_case(copied, site, "astar_post")
    assert case["origin"] == "best_candidate"
    assert replay["xy"] == [[0., 0.], [10., 10.], [150., 5.]]
    assert replay["altitude_m"] == 60
    assert manifest["origin_xyz_m"] == [500000., 5600000., 170.]
    source = ET.parse(world)
    assert len(source.findall(".//collision")) == len(source.findall(".//visual"))
    assert all("/" not in element.text for element in source.findall(".//mesh/uri"))
    runtime = tmp_path / "runtime.sdf"
    write_camera_world(world, runtime, (0, 0, 60), 320, 240, 2, 150)
    sdf = ET.parse(runtime)
    assert sdf.find(".//clip/far").text == "150"
    assert all(element.text.startswith("file:") for element in sdf.findall(".//mesh/uri"))


def test_mesh_triangles_face_up_and_match_height_sampling():
    dem = np.array([[0., 2.], [4., 9.]])
    valid = np.array([[True]])
    assert list(preflight_world.tile_faces(valid)) == [(1, 3, 2), (2, 3, 4)]
    y = preflight_world.TILE
    terrain = {(0, 0): (dem, valid)}
    assert preflight_world.terrain_height(terrain, 7.5, y - 7.5) == 1.5
    assert preflight_world.terrain_height(terrain, 22.5, y - 22.5) == 6


def test_coverage_checks_between_waypoints():
    mask = np.ones((3, 5), dtype=bool)
    mask[1, 2] = False
    coverage = (mask, Affine.identity())
    assert not _covered_segment((.5, 1.5), (4.5, 1.5), coverage)
    assert _covered_segment((.5, .5), (4.5, .5), coverage)


def test_colab_export_includes_gazebo_subprocess_worker(tmp_path):
    export_code(tmp_path)
    worker = tmp_path / "scripts" / "arrival_experiment" / WORKER.name
    assert worker.read_text(encoding="utf-8") == WORKER.read_text(encoding="utf-8")


@pytest.mark.parametrize(("codename", "native_python"), [("jammy", "python3.10"), ("noble", "python3.12")])
def test_gazebo_setup_uses_the_ubuntu_python_for_apt_bindings(tmp_path, monkeypatch, codename, native_python):
    monkeypatch.setattr(colab_setup.platform, "freedesktop_os_release",
                        lambda: {"ID": "ubuntu", "UBUNTU_CODENAME": codename})
    monkeypatch.setattr(colab_setup.os, "geteuid", lambda: 0, raising=False)
    monkeypatch.delenv("ARRIVAL_GAZEBO_PYTHON", raising=False)
    commands = []
    monkeypatch.setattr(colab_setup, "run", lambda *command, **kwargs: commands.append(command))
    colab_setup.setup(tmp_path, sensors=False)
    install = next(command for command in commands if command[:2] == ("apt-get", "install"))
    probe = next(command for command in commands if "-I" in command)
    assert native_python in install
    assert probe[0] == colab_setup.gazebo_python() == f"/usr/bin/{native_python}"


def test_site_retry_replaces_error_rows_and_preserves_other_sites(tmp_path):
    summary = tmp_path / "results"
    for site in ("Agro", "Berezivka"):
        (summary / site).mkdir(parents=True)

    def save_completed(site):
        for method in METHODS:
            path = summary / site / f"{method}.json"
            save_json(path, dict(site=site, method=method, origin="no_route", route=None,
                                 planning=None, independent={}))

    before = dict(source_sha256={"Berezivka": {"mission_points": "old"}}, code_sha256={}, radius_m=5)
    after = dict(before, source_sha256={"Berezivka": {"mission_points": "new"}})
    save_completed("Agro")
    agro = (summary / "Agro/time_only_astar.json").read_bytes()
    check_site_update(before, after, tmp_path, "Berezivka")
    write_campaign_report(summary, {"Berezivka": "Invalid mission points"})
    save_completed("Berezivka")
    rows = write_campaign_report(summary, {})
    with (summary / "summary.csv").open(encoding="utf-8", newline="") as stream:
        assert len(list(csv.DictReader(stream))) == len(rows) == 8
    assert all(row["origin"] == "no_route" for row in rows)
    assert (summary / "Agro/time_only_astar.json").read_bytes() == agro
    with pytest.raises(ValueError, match="changed Berezivka inputs"):
        check_site_update(before, after, tmp_path, "Berezivka")

"""Prepare the procedural woodland or the upstream PX4 Baylands world."""

import os
from pathlib import Path
import subprocess
from urllib.parse import quote, unquote, urlsplit
from urllib.request import urlopen
import xml.etree.ElementTree as ET

import cv2
import numpy as np


BAYLANDS_URL = "https://raw.githubusercontent.com/PX4/PX4-gazebo-models/main/worlds/baylands.sdf"


def fuel_model_uri(uri):
    """Download a Fuel model if necessary and return its versioned URI."""
    url = urlsplit(uri)
    api, owner, kind, model, *version = unquote(url.path).strip("/").split("/")
    if url.scheme != "https" or url.netloc != "fuel.gazebosim.org" or kind != "models":
        raise ValueError(f"Unexpected Baylands model URL: {uri}")
    base = f"{url.scheme}://{url.netloc}/{api}/{owner}/{kind}/{quote(model)}"
    cache = Path(os.environ.get("GZ_FUEL_CACHE_PATH", Path.home() / ".gz/fuel"))
    cache.mkdir(parents=True, exist_ok=True)
    models = cache / url.netloc / owner.lower() / kind

    def cached_versions():
        if not models.is_dir():
            return []
        return [int(item.name) for entry in models.iterdir()
                if entry.is_dir() and unquote(entry.name).casefold() == model.casefold()
                for item in entry.iterdir() if item.name.isdecimal()
                and (item / "model.config").is_file()]

    versions = cached_versions()
    wanted = int(version[0]) if version else None
    if (wanted is None and not versions) or (wanted is not None and wanted not in versions):
        download = f"{base}/{wanted}" if wanted is not None else base
        print(f"Downloading Gazebo Fuel model {download}", flush=True)
        subprocess.run(["gz", "fuel", "download", "-v", "3", "-u", download], check=True, timeout=600)
        versions = cached_versions()
    if not versions or (wanted is not None and wanted not in versions):
        raise FileNotFoundError(f"Gazebo Fuel did not cache {uri} under {models}")
    return f"{base}/{wanted if wanted is not None else max(versions)}"


def make_baylands(path):
    with urlopen(BAYLANDS_URL, timeout=30) as response:
        root = ET.fromstring(response.read())
    world = root.find("./world[@name='baylands']")
    if world is None or not world.findall("include/uri"):
        raise ValueError("The upstream file did not contain the Baylands world and its models")
    for uri in world.findall("include/uri"):
        uri.text = fuel_model_uri(uri.text.strip())
    write_world(root, path)


def write_world(root, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".partial")
    ET.indent(root)
    ET.ElementTree(root).write(temporary, encoding="utf-8", xml_declaration=True)
    temporary.replace(path)


def ground_texture(path, rng):
    size = 1536
    x = np.linspace(-105, 105, size)[None, :]
    y = np.linspace(105, -105, size)[:, None]
    forest = np.clip((y - 4 - 4 * np.sin(x / 14)) / 8, 0, 1)
    rgb = np.array([157, 150, 102]) + forest[..., None] * np.array([-75, -49, -43])
    for cells, amplitude in [(24, 18), (85, 7), (260, 3)]:
        noise = cv2.resize(rng.normal(size=(cells, cells)), (size, size), interpolation=cv2.INTER_LINEAR)
        rgb += (noise * amplitude * (.55 + .45 * forest))[..., None]
    trail = np.abs(y - (18 + 2.2 * np.sin(x / 13))) < 1.3
    rgb[trail] = .30 * rgb[trail] + .70 * np.array([171, 135, 88])
    if not cv2.imwrite(str(path), np.clip(rgb[..., ::-1], 0, 255).astype(np.uint8)):
        raise OSError(f"Could not write terrain texture {path}")


def make_world(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(8128)
    ground_texture(directory / "terrain.png", rng)
    # Explicit UVs keep the image and the trees in the same north/east frame.
    (directory / "terrain.obj").write_text(
        "v -105 -105 0\nv 105 -105 0\nv 105 105 0\nv -105 105 0\n"
        "vt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\nvn 0 0 1\n"
        "f 1/1/1 2/2/1 3/3/1\nf 1/1/1 3/3/1 4/4/1\n", encoding="ascii")
    root = ET.fromstring("""<sdf version="1.9"><world name="arrival">
      <physics name="arrival" type="ignored">
        <max_step_size>0.01</max_step_size><real_time_factor>1</real_time_factor>
      </physics>
      <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
      <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
      <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
      <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors">
        <render_engine>ogre2</render_engine>
      </plugin>
      <scene><ambient>0.64 0.64 0.64 1</ambient><background>0.5 0.65 0.75 1</background></scene>
      <light name="sun" type="directional">
        <cast_shadows>true</cast_shadows><pose>0 0 100 0 0 0</pose>
        <diffuse>0.8 0.77 0.68 1</diffuse><specular>0.1 0.1 0.1 1</specular>
        <direction>-0.34 0.27 -0.9</direction>
      </light>
      <model name="woodland"><static>true</static><link name="terrain">
        <visual name="ground">
          <geometry><mesh><uri>terrain.obj</uri></mesh></geometry>
          <material><diffuse>1 1 1 1</diffuse><pbr><metal>
            <albedo_map>terrain.png</albedo_map><roughness>1</roughness><metalness>0</metalness>
          </metal></pbr></material>
        </visual>
      </link></model>
    </world></sdf>""")
    link = root.find("./world/model/link")

    def visual(name, position, shape, dimensions, colour):
        item = ET.SubElement(link, "visual", name=name)
        ET.SubElement(item, "pose").text = " ".join(f"{v:.4f}" for v in (*position, 0, 0, 0))
        geometry = ET.SubElement(ET.SubElement(item, "geometry"), shape)
        for key, value in dimensions.items():
            ET.SubElement(geometry, key).text = value
        material = ET.SubElement(item, "material")
        for tag in ("ambient", "diffuse"):
            ET.SubElement(material, tag).text = " ".join(f"{v:.3f}" for v in (*colour, 1.))

    for i in range(255):
        east, north = rng.uniform([-79, -7], [79, 77])
        if (north < 5 + 5 * np.sin(east / 14) or abs(north - (18 + 2.2 * np.sin(east / 13))) < 2
                or ((east + 17) / 9)**2 + ((north - 39) / 10)**2 < 1):
            continue
        height, radius = rng.uniform(3.5, 10), rng.uniform(1.15, 2.9)
        shade = rng.uniform(.75, 1.15)
        visual(f"trunk{i}", (east, north, height * .32), "cylinder",
               {"radius": f"{radius * .11:.3f}", "length": f"{height * .64:.3f}"}, (.24, .15, .07))
        visual(f"crown{i}", (east, north, height * .67), "ellipsoid",
               {"radii": f"{radius:.3f} {radius * .82:.3f} {height * .33:.3f}"},
               np.array([.18, .34, .115]) * shade)
        visual(f"tip{i}", (east + radius * .37, north - radius * .34, height * .73), "ellipsoid",
               {"radii": f"{radius * .68:.3f} {radius * .75:.3f} {height * .22:.3f}"},
               np.array([.29, .42, .15]) * shade)

    for i in range(65):
        east, north = rng.uniform([-72, -65], [72, 71])
        radius = rng.uniform(.28, 1.3)
        grey = rng.uniform(.31, .58)
        visual(f"stone{i}", (east, north, .1), "ellipsoid",
               {"radii": f"{radius:.3f} {radius * .74:.3f} {radius * .45:.3f}"},
               (grey, grey * .91, grey * .80))

    world = directory / "world.sdf"
    write_world(root, world)
    return world


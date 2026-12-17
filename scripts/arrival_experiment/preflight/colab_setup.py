"""Install the Gazebo renderer and optional OpenVINS/CAMP sensor dependencies."""

import argparse
import os
from pathlib import Path
import platform
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[3]
DISTRO_PYTHON = {"jammy": "python3.10", "noble": "python3.12"}


def run(*args, **kwargs):
    subprocess.run([str(arg) for arg in args], cwd=ROOT, check=True, **kwargs)


def ubuntu_codename():
    release = platform.freedesktop_os_release()
    codename = release.get("UBUNTU_CODENAME", release.get("VERSION_CODENAME"))
    if release.get("ID") != "ubuntu" or codename not in DISTRO_PYTHON:
        raise RuntimeError(f"Gazebo setup requires Ubuntu Jammy or Noble. Found {release.get('PRETTY_NAME')}")
    return codename


def gazebo_python():
    override = os.environ.get("ARRIVAL_GAZEBO_PYTHON")
    return override or f"/usr/bin/{DISTRO_PYTHON[ubuntu_codename()]}"


def setup(cache, *, sensors):
    codename = ubuntu_codename()
    sudo = () if os.geteuid() == 0 else ("sudo",)
    apt = (*sudo, "apt-get")
    key = "/usr/share/keyrings/pkgs-osrf-archive-keyring.gpg"
    osrf = f"deb [signed-by={key}] https://packages.osrfoundation.org/gazebo/ubuntu-stable {codename} main\n"
    run(*sudo, "curl", "-fsSL", "--retry", "3", "https://packages.osrfoundation.org/gazebo.gpg", "-o", key)
    run(*sudo, "tee", "/etc/apt/sources.list.d/gazebo-stable.list", input=osrf, text=True,
        stdout=subprocess.DEVNULL)
    run(*apt, "update", "-qq")
    run(*apt, "install", "-y", "-qq", DISTRO_PYTHON[codename], "gz-harmonic", "python3-gz-transport13",
        "python3-gz-msgs10", "libegl-mesa0", "libgl1-mesa-dri")
    run(gazebo_python(), "-I", "-c", "from gz.transport13 import Node; from gz.msgs10.image_pb2 import Image")
    run(sys.executable, "-m", "pip", "install", "-q", "-r",
        ROOT / "scripts/visibility_localization/requirements-roma-colab.txt",
        "rasterio", "affine", "pyproj", "geopandas", "psutil")
    if not sensors:
        return
    run(sys.executable, "-c", "import torch; assert torch.cuda.is_available(), 'Select a GPU runtime'")
    run(*apt, "install", "-y", "-qq", "build-essential", "cmake", "git", "pkg-config",
        "libeigen3-dev", "libopencv-dev", "libceres-dev", "libboost-system-dev",
        "libboost-filesystem-dev", "libboost-thread-dev", "libboost-date-time-dev")
    cache.mkdir(parents=True, exist_ok=True)
    vins, upstream = cache / "open_vins", cache / "AnyVisLoc"
    if not vins.exists():
        run("git", "clone", "--depth", "1", "--branch", "v2.7", "https://github.com/rpng/open_vins.git", vins)
    run("bash", ROOT / "scripts/arrival_experiment/build_openvins.sh", vins, cache / "open_vins_build")
    run(sys.executable, "-c", "from scripts.visibility_localization.colab import checkout_upstream; "
        "import sys; checkout_upstream(sys.argv[1])", upstream)
    checkpoint = cache / "CAMP.pth"
    if not checkpoint.is_file():
        url = subprocess.check_output(
            [sys.executable, "-c", "from scripts.visibility_localization.colab import CAMP_URL; print(CAMP_URL)"],
            cwd=ROOT, text=True).strip()
        partial = checkpoint.with_suffix(".partial")
        run(sys.executable, "-m", "gdown", "--fuzzy", url, "-O", partial)
        partial.replace(checkpoint)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--sensors", action="store_true")
    args = parser.parse_args()
    setup(args.cache.resolve(), sensors=args.sensors)


if __name__ == "__main__":
    main()

from setuptools import find_packages, setup
import os
from glob import glob

package_name = "aruco_uav_landing"

setup(
    name=package_name,
    version="0.0.0",
    packages=find_packages(exclude=["test", "tests", "tests.*"]),
    data_files=[
        ("share/ament_index/resource_index/packages",
            ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "launch"),
            glob(os.path.join("launch", "*.[pxy][yma]"))),
        (os.path.join("share", package_name, "config"), glob("config/*.yaml")),
    ],
    install_requires=["setuptools", "pypylon"],
    extras_require={"predictor": ["clarabel>=0.11", "scipy"]},
    zip_safe=True,
    description="Autonomous UAV landing with ArUco",
    license="MIT",
    entry_points={
        "console_scripts": [
            f"lms_landing = {package_name}.landing:main",
        ],
    },
)

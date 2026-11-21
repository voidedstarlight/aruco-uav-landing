from setuptools import find_packages, setup
import os
from glob import glob

package_name = "movement_test"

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
        (os.path.join("share", package_name, "config"), ["config/landing.yaml"]),
    ],
    install_requires=["setuptools", "pypylon"],
    zip_safe=True,
    description="Movements test",
    license="MIT",
    entry_points={
        "console_scripts": [
                "unaided_landing = movement_test.unaided_landing:main",
                "px4_movement_node = " + package_name + ".movement:main",
        ],
    },
)

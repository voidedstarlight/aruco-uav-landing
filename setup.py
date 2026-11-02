from setuptools import find_packages, setup
import os
from glob import glob

package_name = "movement_test"

setup(
    name=package_name,
    version="0.0.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages",
            ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "launch"),
            glob(os.path.join("launch", "*.[pxy][yma]"))),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    description="Movements test",
    license="MIT",
    entry_points={
        "console_scripts": [
                "px4_offboard_node = " + package_name + ".movement:main",
        ],
    },
)

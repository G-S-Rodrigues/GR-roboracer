"""Build metadata for the roboracer_bringup ROS package."""

from glob import glob

from setuptools import find_packages, setup

package_name = "roboracer_bringup"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        (
            "share/ament_index/resource_index/packages",
            ["resource/" + package_name],
        ),
        ("share/" + package_name, ["package.xml"]),
        (
            "share/" + package_name + "/launch",
            glob("launch/*.launch.py"),
        ),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Guilherme Rodrigues",
    maintainer_email="guilherme6821@gmail.com",
    description="Launch files and the vertical slice's support node.",
    license="MIT",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "roboracer_bringup_support = roboracer_bringup.support_node:main",
            "roboracer_bringup_teleop = roboracer_bringup.teleop_node:main",
            "roboracer_bringup_keyboard = roboracer_bringup.keyboard_node:main",
            "roboracer_bringup_raceline_view = "
            "roboracer_bringup.raceline_view_node:main",
        ],
    },
)

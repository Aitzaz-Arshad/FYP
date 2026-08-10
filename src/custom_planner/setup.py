import os
from glob import glob
from setuptools import find_packages, setup

package_name = 'custom_planner'

setup(
    name=package_name,
    version='0.0.1',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='aitzaz',
    maintainer_email='aitzaz@todo.todo',
    description='Custom A* global path planner with path smoothing for ROS 2',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'planner_node = custom_planner.planner_node:main',
        ],
    },
)

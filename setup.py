from glob import glob
import os
from setuptools import find_packages, setup

package_name = 'rm_vision_autoaim'

setup(
    name=package_name,
    version='1.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='WDR Vision',
    maintainer_email='ros@wdr.team',
    description='RoboMaster Vision Auto-Aim S0-S5 Pipeline for Daedalus Simulator',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'fps_monitor = rm_vision_autoaim.s0.fps_monitor_node:main',
            'manual_gimbal = rm_vision_autoaim.s0.manual_gimbal_node:main',
            'autoaim_node = rm_vision_autoaim.nodes.autoaim_node:main',
            'power_rune_node = rm_vision_autoaim.s5_rune.power_rune:main',
        ],
    },
)

from glob import glob
import os

from setuptools import find_packages, setup

package_name = 'fm_task_manager'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='chris',
    maintainer_email='chris@todo.todo',
    description='MVP task state machine for PX4 SITL and the flying manipulator arm.',
    license='MIT',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'fast_mvp_task = fm_task_manager.fast_mvp_task:main',
            'hover_arm_task = fm_task_manager.hover_arm_task:main',
            'manual_flight_arm_teleop = fm_task_manager.manual_flight_arm_teleop:main',
        ],
    },
)

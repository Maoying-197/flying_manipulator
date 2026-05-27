from glob import glob
import os

from setuptools import find_packages, setup

package_name = 'fm_rl'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='chris',
    maintainer_email='chris@todo.todo',
    description='DDPG training utilities for the flying manipulator grasp task.',
    license='MIT',
    extras_require={'test': ['pytest']},
    entry_points={
        'console_scripts': [
            'ddpg_grasp_train = fm_rl.ddpg_grasp_train:main',
            'ddpg_training_monitor = fm_rl.ddpg_training_monitor:main',
            'ppo_grasp_train = fm_rl.ppo_grasp_train:main',
            'project_dashboard = fm_rl.project_dashboard:main',
        ],
    },
)

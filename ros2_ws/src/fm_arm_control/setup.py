from glob import glob
import os

from setuptools import find_packages, setup

package_name = 'fm_arm_control'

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
    description='Preset trajectory senders and controller config for the flying manipulator arm.',
    license='MIT',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'send_arm_pose = fm_arm_control.send_arm_pose:main',
            'send_arm_sequence = fm_arm_control.send_arm_sequence:main',
            'teach_arm_sequence = fm_arm_control.teach_arm_sequence:main',
        ],
    },
)

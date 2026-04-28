from setuptools import setup
import os
from glob import glob

package_name = 'multi_object_tracker'

# Include YOLO model files (if any)
model_files = [
    ('share/' + package_name + '/models', glob('models/*.pt')),  # YOLO weights
    ('share/' + package_name + '/configs', glob('configs/*.yaml'))  # YOLO configs
]

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ] + model_files,
    install_requires=[
        'setuptools==65.5.0',  # Pinned for ROS 2 compatibility
        'numpy',
        'opencv-python>=4.5.0',
        'ultralytics>=8.0.0'  # YOLOv8
    ],
    zip_safe=False,  # Required for OpenCV compatibility
    entry_points={
        'console_scripts': [
            'tracker_node = multi_object_tracker.tracker_node:main'
            # Single entry point for your tracker node
        ],
    },
)
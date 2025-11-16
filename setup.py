"""Setup script for Hide and Seek RL Environment."""
from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="hide-seek-rl",
    version="0.1.0",
    author="RL Team",
    description="Multi-agent hide-and-seek RL environment with Webots",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/hide-seek-rl",
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    python_requires=">=3.11",
    install_requires=[
        "torch>=2.0.0",
        "gymnasium>=0.29.0",
        "stable-baselines3[extra]>=2.0.0",
        "ray[rllib]>=2.8.0",
        "numpy>=1.24.0",
        "opencv-python>=4.8.0",
        "pillow>=10.0.0",
        "tensorboard>=2.14.0",
        "wandb>=0.15.0",
        "matplotlib>=3.7.0",
        "plotly>=5.17.0",
        "dash>=2.14.0",
        "pyyaml>=6.0",
        "tqdm>=4.66.0",
        "scipy>=1.11.0",
    ],
)


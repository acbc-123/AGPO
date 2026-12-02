from pathlib import Path

from setuptools import find_packages, setup

ROOT = Path(__file__).parent
SKIP_IN_INSTALL = "minkowskiengine"


def read_requirements():
    deps = []
    for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if not line or SKIP_IN_INSTALL in line.lower():
            continue
        deps.append(line)
    return deps


setup(
    name="agpo",
    version="1.0.0",
    description=(
        "Affinity-Guided Pseudo-Label Optimization for Weakly Supervised 3D LiDAR Segmentation"
    ),
    long_description=(ROOT / "README.md").read_text(encoding="utf-8"),
    long_description_content_type="text/markdown",
    packages=find_packages(include=["AGPO", "AGPO.*"]),
    package_data={"AGPO": ["dataset/config/*.yaml"]},
    python_requires=">=3.9",
    install_requires=read_requirements(),
)
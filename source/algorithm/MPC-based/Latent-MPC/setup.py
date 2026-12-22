from pathlib import Path

from setuptools import find_packages, setup


PACKAGE_ROOT = Path(__file__).resolve().parent


setup(
    name="latent-mpc-autonomous-driving",
    version="0.1.0",
    description="Latent-space MPC highway driving agent",
    long_description=(PACKAGE_ROOT / "README.md").read_text(encoding="utf-8"),
    long_description_content_type="text/markdown",
    packages=find_packages(where=".", include=["LatentMPC", "LatentMPC.*"]),
    package_data={"LatentMPC.gui": ["index.html"]},
    python_requires=">=3.12",
    install_requires=[
        "gymnasium>=1.2.3",
        "highway-env",
        "matplotlib",
        "numpy>=2.4.2",
        "pillow",
        "PyYAML>=6.0.2",
        "torch>=2.10.0",
    ],
    zip_safe=False,
)

from pathlib import Path

from setuptools import find_packages, setup

root = Path(__file__).resolve().parent
profiles = {
    f"attention_sim.hardware.profiles.{directory.name}": directory.relative_to(root).as_posix()
    for directory in sorted((root / "data/profiles").iterdir())
    if directory.is_dir() and any(directory.glob("*.json"))
}

setup(
    packages=find_packages(include=["attention_sim*"]) + list(profiles),
    package_dir=profiles,
    package_data={package: ["*.json"] for package in profiles},
    # These two primitive inputs build other profiles offline.
    exclude_package_data={"attention_sim.hardware.profiles.b200": ["mla.json", "vllm.json"]},
)

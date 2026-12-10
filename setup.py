from pathlib import Path

from setuptools import find_packages, setup

root = Path(__file__).resolve().parent
profiles = {
    f"attention_sim.hardware.profiles.{directory.name}": directory.relative_to(root).as_posix()
    for directory in sorted((root / "data/profiles").iterdir())
    if directory.is_dir() and any(directory.glob("*.json"))
}

setup(
    packages=find_packages(
        include=["attention_sim*", "harness*", "microbench*", "benchmarks*"]
    )
    + list(profiles)
    + ["harness.catalog"],
    package_dir={
        **profiles,
        "harness.catalog": "configs/suites",
    },
    package_data={
        "microbench": ["cuda/mla/*.cu", "cuda/dsa/*.cu", "cuda/dsa/build.sh", "cuda/dsa/FlashMLA-LICENSE"],
        **{package: ["*.json"] for package in profiles},
        "harness.catalog": [
            "ops_simu.csv.gz",
            "mla/catalog.csv.gz",
            "mla/context.csv.gz",
            "mla/prefill_suite.json",
            "mla/chunk.json",
            "mla/prefill_nonsplit.json",
            "mla/prefill_precision.json",
            "mla/prefill_split.json",
            "mla/suite.json",
            "mla/confirmation.json",
            "mla/fp8_decode.json",
            "mla/module.json",
            "mla/projection_confirmation.json",
        ],
    },
)

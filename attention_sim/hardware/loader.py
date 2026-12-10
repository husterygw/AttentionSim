"""Frozen portable CPU profile, with content and capability validation."""

from functools import lru_cache
import hashlib
import json
from pathlib import Path


def digest(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def profile_path(name, *, device="b200"):
    if device in ("", ".", "..") or Path(device).name != device:
        raise ValueError(f"invalid profile device: {device!r}")
    bundled = Path(__file__).resolve().parent / "profiles" / device / name
    if bundled.is_file():
        return bundled
    return Path(__file__).resolve().parents[2] / "data" / "profiles" / device / name


def read_profile(name, path=None, *, device="b200"):
    source = Path(path) if path is not None else profile_path(name, device=device)
    try:
        data = json.loads(source.read_text())
    except FileNotFoundError as error:
        if path is not None:
            raise
        raise FileNotFoundError(f"no frozen profile {name!r} for {device}: {source}") from error
    if data.get("id") != digest({k: v for k, v in data.items() if k != "id"}):
        raise ValueError(f"invalid profile digest: {name}")
    return data


def load(path=None, *, device="b200"):
    data = read_profile("profile.json", path, device=device)
    if data["schema"] != 1 or data["device"] != device:
        raise ValueError(f"incompatible attention profile for {device}")
    return data


@lru_cache(maxsize=1)
def paired_profile():
    return read_profile("paired_split.json")


@lru_cache(maxsize=1)
def page_profile():
    return read_profile("page_pipeline.json")

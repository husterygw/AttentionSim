"""Replay sealed pre-reorganization forecasts against the current implementation."""

import json
from pathlib import Path
from .native import sha


# SHA-256 of each entire published lock, including its original source fingerprints.
PUBLISHED = {
    "final_predictions.json": "7d9bdbcdeaffb9031f9f4ce8d1dd098ec9b0f590812ecd7a10597826d09e0fc2",
    "fp8_frozen.json": "6f714264fb705664c94870c78b58e1660e641f1a49bb525a95768a199bf9f2f4",
    "grouped_frozen.json": "23a32a8a3ee1d04f3a6c71b3ff12e0e025e5db2c002ca486023fc44bcfa810a7",
    "decode_io_frozen.json": "f8c1ed5b54eaebea94c73e16821cb2cd312acd3dbb7cbe33011d449ce4962c16",
    "paired_split_frozen.json": "e7af88a35d72c2731a0b939c12a5cdcdbcdc60c6f5f1ac660f8a87da198ab32e",
    "page_pipeline_frozen.json": "4f4a413d6f7ccc225e677a63125082172f6a1ce4fc709955c444f5d88fca0f89",
    "vllm_waves_frozen.json": "50a526301454ce1096f54cd232bab2cfc27a824dfec9a3a0df2d9b54b44c2ab8",
}


def is_published(path):
    return sha(path) in PUBLISHED.values()


def check_forecast(path, current, source_fields):
    """Check metadata and numerical predictions; historical source IDs belong to the lock."""
    frozen = json.loads(Path(path).read_text())
    if is_published(path):
        if not all(key in frozen and key in current for key in source_fields):
            raise ValueError("missing source provenance")
        frozen = {k: v for k, v in frozen.items() if k not in source_fields}
        current = {k: v for k, v in current.items() if k not in source_fields}
    if current != frozen:
        raise ValueError("predictions differ from frozen record")

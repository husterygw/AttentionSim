"""Locator for released resource measurements and validator modules."""

import json
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory

from harness import resource_campaign
from harness.validation import dsa_resource, m7

RAW, REPORTS = m7.RAW, m7.REPORTS
WORKERS = {
    "worker_paged": (
        "worker_paged_decode",
        "confirmation_native confirmation_controlled",
    ),
    "worker_paged_fp8": (
        "worker_paged_fp8",
        "native_fp8 native_bf16 controls writer_probe",
    ),
    "worker_mla": ("worker_mla", "native controls"),
    "worker_mla_expanded": (
        "worker_mla_expanded",
        "native_first native_history controls",
    ),
    "dsa_indexer": ("dsa_indexer_resource", "native controls"),
    "dsa_prefill_indexer": (
        "dsa_prefill_indexer_resource",
        "default workspace numeric",
    ),
}
DELTA = dict(
    recurrent="recurrent",
    rm20="chunk_score",
    rm21="delta_module",
    speculative="speculative",
)


def load(path):
    return json.loads(path.read_text())


def validator(name):
    return import_module("harness.validation." + name)


def snapshot(name):
    if name == "dense":
        return REPORTS / "score_ready.json"
    folder = "dsa/stages" if name == "dsa" else name
    return (
        REPORTS
        / folder
        / ("confirmation_score.json" if name == "worker_paged" else "score.json")
    )

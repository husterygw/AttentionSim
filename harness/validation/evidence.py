"""Offline scoring of frozen observations across source reorganizations."""

import json
from pathlib import Path

from attention_sim.hardware.loader import digest

REPLAYS = Path(__file__).resolve().parents[2] / "configs/resource/replay.json"


def matches_source(frozen, current):
    """Accept only the original source or the exact replay bound to this forecast.

    Callers verify the forecast content ID first. Capture and publication retain
    their original source checks and do not consult the replay manifest.
    """
    original = next(frozen[k] for k in ("sources", "source_sha256", "model_sha256", "model") if k in frozen)
    if original == current:
        return True
    return json.loads(REPLAYS.read_text()).get(frozen["id"]) == digest(current)


def forecast_digest(rows, expected=None):
    """Use the current engine label for new Delta forecasts, including new captures."""
    current = digest(rows)
    if expected is None or current == expected:
        return current

    # The archived schema includes the engine label in each complete prediction.
    def record(value):
        if isinstance(value, dict) and value.get("engine") == "resource":
            return dict(value, engine="resource_v3")
        return value

    archived = digest([[record(value) for value in row] for row in rows])
    return archived if archived == expected else current


def legacy_fields(prediction):
    return {"legacy": prediction["legacy"]} if "legacy" in prediction else {}


def matches_forecast(frozen, current):
    """Compare complete prepared forecasts, including the model source hash."""
    if frozen == current:
        return True
    if frozen["cases"] != current["cases"] or frozen.get("model_sha256") == current.get("model_sha256"):
        return False
    return json.loads(REPLAYS.read_text()).get(digest(frozen)) == digest(current)

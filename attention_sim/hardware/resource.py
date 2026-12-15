"""Frozen schema-2 evidence for B200 resource modeling."""

import json
from pathlib import Path

from attention_sim.hardware.loader import digest, profile_path
from attention_sim.microarch.service_curve import curve


def load_resource(hardware=None):
    source = Path(hardware) if hardware is not None else profile_path("resource_profile.json")
    profile = json.loads(source.read_text())
    if (profile.get("schema"), profile.get("device"), profile.get("architecture")) != (2, "b200", "sm100"):
        raise ValueError("expected a B200 SM100 resource profile")
    if profile.get("id") != digest({k: v for k, v in profile.items() if k != "id"}):
        raise ValueError("invalid resource profile digest")
    return profile


def service(profile, route, probe, geometry, ctas):
    """Interpolate only within the frozen geometry and active-CTA domains."""
    table = profile["routes"][route]["compound"][probe]
    bounds = profile["routes"][route]["geometry"]
    if not 1 <= ctas <= profile["inventory"]["sm_count"] or not 1 <= geometry <= bounds:
        raise ValueError("shape outside the measured resource domain")
    # Rows below the first sampled extent use the smallest physical subtile
    # measurement. The kernel still emits a full physical subtile.
    return {
        field: curve({
            g: curve({count: cell[field] for count, cell in domain.items()}, ctas)
            for g, domain in table.items()
        }, geometry)
        for field in ("setup_us", "step_us")
    }


def phase(profile, route, name, ctas):
    return curve(profile["routes"][route]["phases_us"][name], ctas)


def stream_rate(profile, level, tile_bytes, ctas):
    if "worker_rates" in profile:
        rates = profile["worker_rates"]
        return min(ctas * rates[level + "_one"], rates[level + "_peak"])
    return curve({
        packet: curve(by_ctas, ctas)
        for packet, by_ctas in profile["memory"][level].items()
    }, tile_bytes)


def dense_profile(hardware=None):
    from attention_sim.hardware.loader import read_profile

    base = load_resource(hardware)
    if hardware is not None and base["id"] != load_resource()["id"]:
        return base
    prefill = read_profile("dense_prefill.json")
    if prefill["source"] != base["id"]:
        raise ValueError("incompatible prefill controls")
    return dict(base, steady=read_profile("dense_steady.json"), prefill=prefill)

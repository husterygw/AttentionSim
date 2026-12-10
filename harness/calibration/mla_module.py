"""Fit two nonnegative startup + element service models from isolated CUDA graphs."""

from statistics import median

import numpy as np

from attention_sim.hardware.loader import digest
from harness.validation.mla_eval import verified


def build(path, *, local=False):
    src = verified(path)
    rows = {"rope": [], "rmsnorm": []}
    for r in src["rows"]:
        c = r["case"]
        if local and (
            r["vllm"] != "0.32.0"
            or r["device"] != "NVIDIA B200"
            or "samples_us" in r
            or r["rms_norm_priority"] != ["native"]
        ):
            raise ValueError("expected isolated native 0.32 primitive")
        if (
            c["split"] != ("local_primitive" if local else "primitive")
            or not r["graph"]
            or "archive_protocol_us" in r
        ):
            raise ValueError("expected isolated primitive sample")
        m = c["b"] * c["q"]
        for key, elements in (
            ("q_a_layernorm", m * 1536),
            ("kv_a_layernorm", m * 512),
            ("rotary_emb", m * (c["h"] + 1) * 64),
        ):
            samples = r["primitive_us"][key]
            if local and (
                len(samples) != 7 or not all(np.isfinite(v) and v > 0 for v in samples)
            ):
                raise ValueError("invalid primitive CUDA graph timing")
            rows["rope" if key == "rotary_emb" else "rmsnorm"].append(
                (elements, median(samples))
            )
    services = {}
    for name, pairs in rows.items():
        x, y = np.array(pairs).T
        a = np.column_stack((np.ones_like(x), x / 1e6))
        design = a / y[:, None]
        unit = np.ones_like(y)
        fit = np.linalg.lstsq(design, unit, rcond=None)[0]
        choices = [
            [0, 0],
            *([[fit[0], fit[1]]] if min(fit) >= 0 else []),
            [sum(design[:, 0]) / sum(design[:, 0] ** 2), 0],
            [0, sum(design[:, 1]) / sum(design[:, 1] ** 2)],
        ]
        start, slope = min(choices, key=lambda c: np.linalg.norm(design @ c - unit))
        services[name] = [float(start), float(slope / 1e6)]
    obj = dict(
        kind="deepseek_v3_tp1", device="b200", raw_id=src["id"], services=services
    )
    if local:
        obj.update(runtime="vllm 0.32.0", units=["us", "us/element"])
    return dict(obj, id=digest(obj))

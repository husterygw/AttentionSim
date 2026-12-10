"""Deterministic controlled inputs shared by CPU forecasts and native measurements."""
import numpy as np


# The three variants share Q, KV payload and logical candidate set at each K.
# Layout permutes physical pages together with their contents.
VARIANTS = ("ordered", "shuffle", "pages")
COUNTS = (127, 128, 129, 255, 256, 257, 511, 512, 513)


def operands(rows, k, variant, device_rows=1024):
    rng = np.random.default_rng(72)
    # Keep Q/K fixed across interventions and preserve exact per-row logical sets.
    base = (np.arange(rows)[:, None] + np.arange(k)[None, :]) % device_rows
    if variant == "shuffle":
        base = rng.permuted(base, axis=1)
    pages = np.arange(device_rows // 64)
    if variant == "pages":
        pages = rng.permutation(pages)
    slots = pages[base // 64] * 64 + base % 64
    return base, pages, slots

"""Freeze a wave service model from independent constant-weight CTA-pair programs."""
from statistics import median

from attention_sim.hardware.loader import digest, read_profile
from harness.validation.mla_eval import verified


def build(raw, reference_path=None):
    measurements = verified(raw)
    reference = read_profile("dsa_prefill_resource.json", reference_path)
    if measurements["device"] != "NVIDIA B200" or measurements["sm"] != 148:
        raise ValueError("unexpected calibration platform")
    times = {(r["mode"], r["rows"], r["valid"], r["reuse"], r["cold"]): median(r["samples_us"])
             for r in measurements["rows"]}

    def warm(mode, rows, k):
        return times[mode, rows, k, True, False]

    launch = median(warm("empty", n, 128) for n in (1, 37, 73, 74))
    shell = median((warm("shell", n, 128) - launch) / waves
                   for n, waves in ((73, 1), (74, 1), (148, 2)))
    first = median((warm("overlap", n, 128) - warm("shell", n, 128)) / waves
                   for n, waves in ((73, 1), (74, 1), (148, 2)))

    def steady(mode):
        return median((warm(mode, 74, 128*b) - warm(mode, 74, 128*a)) / (b-a)
                      for a, b in ((2, 4), (4, 8), (8, 16)))

    gather, compute, serial, both = map(steady, ("gather", "compute", "serial", "overlap"))
    if min(launch, shell, first, gather, compute, serial, both) <= 0:
        raise ValueError("nonpositive primitive service")
    # A slope includes pipeline control and barriers. Serial directly measures
    # their combined cost. Only subtract overlap that exceeds timing noise.
    mad = max(median(abs(t-median(r["samples_us"])) for t in r["samples_us"])
              for r in measurements["rows"] if r["rows"] == 74 and r["reuse"]
              and not r["cold"] and r["valid"] == 1024 and r["mode"] in ("serial", "overlap"))
    stable = serial - both > max(0.03*serial, 3*mad/8)
    # Compare one valid lane vs a full last tile, at identical issued work.
    payload = median((warm("gather", 74, hi) - warm("gather", 74, lo)) / 127
                     for lo, hi in ((1,128), (129,256), (897,1024)))
    payload = min(gather/128, max(0., payload))
    timing = dict(launch_us=launch, shell_us=shell, first_tile_us=first,
                  gather_full_us=gather, compute_full_us=compute,
                  serial_tile_us=serial, gather_us_per_valid=payload)
    if stable:
        timing["paired_saving_us"] = serial-both  # includes removed inter-tile serialization barriers
    doc = dict(kind="dsa_head128_pipeline", base_id=reference["base_id"], device="b200",
               probe_id=measurements["id"], map_profile_id=reference["id"], timing=timing,
               soft_scores_per_us=reference["rates"]["soft_scores_per_us"],
               map_one_us=reference["rates"]["map_one_us"],
               map_rows_per_us=reference["rates"]["map_rows_per_us"])
    return dict(doc, id=digest(doc))


def build_cluster(raw, reference_path=None):
    """Half-to-full single-wave difference with matched empty launches."""
    first = build(raw, reference_path)
    records = verified(raw)["rows"]
    t = {(r["mode"], r["rows"]):median(r["samples_us"]) for r in records
         if r["valid"]==128 and r["reuse"] and not r["cold"]}
    # Remove the change of empty-launch service with grid size. Use the two
    # independently sampled nearly full grids to reduce single-point noise.
    half = t["overlap",37]-t["empty",37]
    slopes = [(t["overlap",n]-t["empty",n]-half) / ((n-37)/74) for n in (73,74)]
    slope = max(0., median(slopes))
    doc = {k:v for k,v in first.items() if k!="id"}
    doc["single_wave_fill_us"] = slope
    return dict(doc, id=digest(doc))

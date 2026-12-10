"""Import pinned dense attention geometry, independently of measured latency."""

import argparse
import csv
import gzip
import hashlib
import io
import json
from collections import Counter, defaultdict
from pathlib import Path

from attention_sim.problem import from_shape
from .native import sha

FIELDS = (
    "phase",
    "batch",
    "q_heads",
    "kv_heads",
    "qk_dim",
    "query",
    "past",
    "window",
    "attention_dtype",
    "kv_dtype",
)
COLUMNS = (
    "op_name",
    "batch_size",
    "num_heads",
    "num_key_value_heads",
    "head_dim",
    "isl",
    "step",
    "window_size",
    "attn_dtype",
    "kv_cache_dtype",
    "beam_width",
    "device",
    "framework",
    "version",
)
ROOT = Path(__file__).resolve().parents[1]
_bundled = Path(__file__).with_name("catalog") / "ops_simu.csv.gz"
DEFAULT_CATALOG = (
    _bundled if _bundled.is_file() else ROOT / "configs/suites/ops_simu.csv.gz"
)


def key(values, phase, cfg):
    op, b, h, g, d, q, p, w, dtype, kv, beam, device, framework, version = values
    if (op, device, framework.lower(), version) != (
        phase + "_attention",
        cfg["device"],
        cfg["runtime"]["framework"],
        cfg["runtime"]["version"],
    ):
        raise ValueError(f"unexpected source identity: {values}")
    if beam != 1 or min(b, h, g, d, q) < 1 or h % g or min(p, w) < 0:
        raise ValueError(f"invalid attention geometry: {values}")
    if (phase == "context" and p != 0) or (phase == "generation" and q != 1):
        raise ValueError(f"unexpected isl/step for {phase}: {values}")
    return phase, b, h, g, d, q, p, w, dtype, kv


def route(row):
    if row["attention_dtype"] != "bfloat16" or row["kv_dtype"] != "bfloat16":
        return "unsupported_dtype"
    if row["qk_dim"] != 128:
        return "unsupported_dimension"
    if row["window"] or (row["query"] == 1 and row["q_heads"] // row["kv_heads"] > 32):
        return "simt_paged"
    return "cutlass_decode" if row["query"] == 1 else "cutlass_prefill"


def problem(row):
    if route(row).startswith("unsupported"):
        raise ValueError(route(row))
    spec = from_shape(shape(row))
    if route(row) == "simt_paged":
        spec.update(layout="paged", page_size=64)
    if row["window"]:
        spec["window"] = row["window"]
    return spec


def shape(row):
    return [row[k] for k in ("batch", "q_heads", "kv_heads", "query", "past")]


def read(catalog):
    with gzip.open(catalog, "rt") as f:
        for row in csv.DictReader(f):
            yield {
                k: v if k in ("phase", "attention_dtype", "kv_dtype", "id") else int(v)
                for k, v in row.items()
            }


def import_shapes(ops, aic, catalog, manifest):
    import pyarrow.parquet as pq
    import yaml

    base = Path(ops) / "data/attention"
    counts = defaultdict(Counter)
    sources = []
    hardware = []
    for cfg_file in sorted((base / "configs").glob("*.yaml")):
        cfg = yaml.safe_load(cfg_file.read_text())
        gpu = cfg["hardware"]
        hardware.append(gpu)
        for phase in ("context", "generation"):
            name = phase + "_attention"
            rel = Path(cfg["data"][name])
            if rel.is_absolute():
                # The pinned H200 configuration uses a path from another machine.
                suffix = rel.parts[rel.parts.index("systems") :]
                path = (
                    rel
                    if rel.is_file()
                    else Path(aic) / "aic-core/src/aiconfigurator_core" / Path(*suffix)
                )
            else:
                path = base / rel.relative_to("data")
            fingerprint = sha(path)
            if fingerprint != cfg["data"][phase + "_sha256"]:
                raise ValueError(f"checksum differs from {cfg_file.name}: {path}")
            source = pq.ParquetFile(path)
            n = 0
            for chunk in source.iter_batches(columns=list(COLUMNS), batch_size=8192):
                for values in zip(*(column.to_pylist() for column in chunk.columns)):
                    counts[key(values, phase, cfg)][gpu] += 1
                    n += 1
            if n != cfg["data"][phase + "_rows"]:
                raise ValueError(f"row count mismatch: {path}")
            sources.append(
                dict(
                    hardware=gpu,
                    phase=phase,
                    config=cfg_file.name,
                    source=str(rel),
                    sha256=fingerprint,
                    rows=n,
                )
            )
    if not counts:
        raise ValueError("no dense attention records")
    hardware.sort()
    catalog.parent.mkdir(parents=True, exist_ok=True)
    per_device = {g: Counter() for g in hardware}
    total = Counter()
    geo = set()
    with (
        catalog.open("wb") as raw,
        gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as zipped,
        io.TextIOWrapper(zipped, encoding="utf-8", newline="") as stream,
    ):
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["id", *FIELDS, *hardware])
        for values, devices in sorted(counts.items()):
            row = dict(zip(FIELDS, values))
            ident = "-".join(map(str, values))
            writer.writerow([ident, *values, *(devices[g] for g in hardware)])
            kind = route(row)
            total[kind] += 1
            geo.add(values[:-2])
            for g in devices:
                per_device[g][kind] += 1
    data = dict(
        source_columns=COLUMNS,
        source_files=sources,
        source_rows=sum(s["rows"] for s in sources),
        shape_recipes=len(counts),
        geometries=len(geo),
        by_route=total,
        per_device_unique=per_device,
        catalog_sha256=sha(catalog),
    )
    manifest.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def sample(catalog, output):
    # Select before measuring. Bound the cost of independent numerical checks.
    groups = defaultdict(list)
    for row in read(catalog):
        kind = route(row)
        if not row["B200"] or kind.startswith("unsupported"):
            continue
        b, h, g, q, p = shape(row)
        if kind == "simt_paged":
            if b * q * h > 512 or q + p > 4096 or b * h * q * (q + p) > 250000:
                continue
        elif b * h * q * (p + q) > 12_000_000 or b * g * (p + q) > 500_000 or q > 2048:
            continue
        family = "MHA" if h == g else "MQA" if g == 1 else "GQA"
        groups[row["phase"], kind, family, "single" if b == 1 else "batch"].append(row)
    selected = []
    for group, rows in sorted(groups.items()):
        r = min(
            rows,
            key=lambda row: hashlib.sha256(
                ("ops-dense-1|" + row["id"]).encode()
            ).digest(),
        )
        selected.append(
            dict(
                id=r["id"],
                phase=r["phase"],
                route=route(r),
                family=group[2],
                shape=shape(r),
                window=r["window"],
            )
        )
    output.write_text(
        json.dumps(
            dict(
                catalog_sha256=sha(catalog),
                selection="one deterministic hash minimum per eligible source phase, route, head family and batch stratum",
                cases=selected,
            ),
            indent=2,
        )
        + "\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    imp = sub.add_parser("import")
    imp.add_argument("--ops", required=True, type=Path)
    imp.add_argument("--aic", required=True, type=Path)
    imp.add_argument("--manifest", required=True, type=Path)
    sam = sub.add_parser("sample")
    sam.add_argument("--output", required=True, type=Path)
    listing = sub.add_parser("list")
    listing.add_argument("--hardware")
    listing.add_argument("--phase", choices=("context", "generation"))
    listing.add_argument(
        "--route",
        choices=(
            "cutlass_prefill",
            "cutlass_decode",
            "simt_paged",
            "unsupported_dtype",
            "unsupported_dimension",
        ),
    )
    listing.add_argument("--limit", type=int)
    one = sub.add_parser("problem")
    one.add_argument("--id", required=True)
    for p in (imp, sam, one, listing):
        p.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    a = parser.parse_args()
    if a.cmd == "import":
        import_shapes(a.ops, a.aic, a.catalog, a.manifest)
    elif a.cmd == "sample":
        sample(a.catalog, a.output)
    elif a.cmd == "list":
        if a.limit is not None and a.limit < 1:
            parser.error("limit must be positive")
        count = 0
        for row in read(a.catalog):
            if a.hardware and a.hardware not in set(row) - set(FIELDS) - {"id"}:
                parser.error(f"unknown source hardware {a.hardware}")
            if (
                (a.hardware and not row[a.hardware])
                or (a.phase and a.phase != row["phase"])
                or (a.route and a.route != route(row))
            ):
                continue
            print(json.dumps(dict(row, route=route(row))))
            count += 1
            if count == a.limit:
                break
    else:
        for r in read(a.catalog):
            if r["id"] == a.id:
                if route(r).startswith("unsupported"):
                    parser.error(route(r))
                print(json.dumps(problem(r), indent=2))
                break
        else:
            parser.error(f"unknown shape recipe {a.id}")


if __name__ == "__main__":
    main()

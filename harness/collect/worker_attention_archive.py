"""Pack per-case worker evidence in panel order for reproducible CPU scoring."""

import argparse
import gzip
import json
from pathlib import Path


def pack(panel, folders, output, *, primitive=False, incomplete=False):
    rows = []
    for case in json.loads(panel.read_text())["rows"]:
        candidates = [folder / f"{case['id']}.json" for folder in folders]
        records = [json.loads(p.read_text()) for p in candidates if p.is_file()]
        if primitive:
            expected = (
                "cold"
                if case["kind"] == "dense" and case["phase"] != "prefill"
                else "resident"
            )
            records = [
                r for r in records if r.get("cache_state", "resident") == expected
            ]
        if not records and incomplete:
            continue
        if len(records) != 1 or records[0]["case"] != case:
            raise ValueError(
                f"missing, duplicated or mismatched evidence for {case['id']}"
            )
        rows.append(records[0])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(
        gzip.compress(
            json.dumps(rows, separators=(",", ":"), allow_nan=False).encode(), mtime=0
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--primitive", action="store_true")
    parser.add_argument("--incomplete", action="store_true")
    args = parser.parse_args()
    pack(
        args.panel,
        args.folders,
        args.output,
        primitive=args.primitive,
        incomplete=args.incomplete,
    )


if __name__ == "__main__":
    main()

"""Same-recipe projections and the evidence boundary of external archives."""

from harness.native import sha
from harness.validation import m7

MIGRATION = m7.ROOT / "reports/migration/b200_to_b300"
RELEVANT = {
    "attention",
    "mla",
    "msa",
    "mla_module",
    "kda",
    "gdn",
    "dsv4_attention",
    "dsa",
}


def archives(data):
    """A version match alone never qualifies an archive for a resource gate."""
    found = []
    for path in sorted(data.glob("*/calibration/b300_sxm/vllm/*/*.parquet")):
        relative = path.relative_to(data)
        if relative.parts[0] not in RELEVANT:
            continue
        version = path.parent.name
        found.append(
            dict(
                file=relative.as_posix(),
                sha256=sha(path),
                vllm=version,
                exclusion="version"
                if version != "0.32.0"
                else "dispatch_dtype_graph_boundary_unverified",
            )
        )
    references = {}
    return dict(
        source_available=data.is_dir(),
        files=found,
        matched_resource_rows=0,
        references=references,
    )

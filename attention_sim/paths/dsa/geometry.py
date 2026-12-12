"""Untimed geometry for the prepared BF16 DSA sparse prefill core."""

from dataclasses import dataclass
from math import ceil

import numpy as np

from attention_sim.ir.resource import StateRef, WorkAmount
from attention_sim.microarch.dsa_prefill_resource import CAPACITY, HEADS, QK, TILE, VALUE
from attention_sim.paths.dsa.prefill_indexer import main_route
from attention_sim.paths.dsa.prefill_selection import access
from attention_sim.paths.mla import prefill as mla_prefill


@dataclass(frozen=True)
class DsaGeometry:
    work: WorkAmount
    index_requested_bytes: int
    state: StateRef
    physical_rows: tuple[tuple[np.ndarray, ...], ...] | None
    near_slot_fraction: float | None


def inspect_dsa_core(requests):
    """Validate uniform first prompts and retain ordered physical IDs when provided."""
    logical_keys = {"id", "query_tokens", "past_tokens"}
    trace_keys = {"selected_ids", "page_table"}
    traced = any(trace_keys & request.keys() for request in requests)
    required = logical_keys | trace_keys if traced else logical_keys
    if any(request.keys() != required for request in requests):
        raise ValueError("expected complete selections and page tables for every request")
    batch, _, n = mla_prefill.shape(dict(
        q_heads=HEADS,
        requests=[{key: request[key] for key in logical_keys} for request in requests],
    ))
    if main_route(n) != "sparse_mqa" or batch > 128 or batch * n > 8192:
        raise ValueError("unsupported prepared sparse MQA shape")

    lengths = tuple(min(row + 1, CAPACITY) for row in range(n))
    selected = batch * sum(lengths)
    issued = batch * sum(ceil(length / TILE) * TILE for length in lengths)
    near = access(batch, n, requests) if traced else None
    physical_rows = None
    unique_bytes = None
    if traced:
        by_request = []
        for request in requests:
            pages = np.asarray(request["page_table"], dtype=np.int64)
            request_rows = []
            for row, length in zip(request["selected_ids"], lengths):
                ids = np.asarray(row[:length], dtype=np.int64)
                physical = pages[ids // 64] * 64 + ids % 64
                physical.setflags(write=False)
                request_rows.append(physical)
            by_request.append(tuple(request_rows))
        physical_rows = tuple(by_request)
        unique_bytes = sum(
            np.unique(np.concatenate(rows)).size for rows in physical_rows
        ) * QK * 2
    return DsaGeometry(
        WorkAmount(
            selected, issued, selected * 2 * HEADS * (QK + VALUE),
            issued * 2 * HEADS * (QK + VALUE), selected * 2 * (QK + VALUE),
            unique_bytes,
        ),
        index_requested_bytes=issued * 2 * 4 + batch * n * 4,
        state=StateRef("latent_kv", "caller_prepared_physical_page_tables"),
        physical_rows=physical_rows,
        near_slot_fraction=near,
    )
